import os
import uuid
import sys
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv

# Import standard LangChain Core classes (compatible with LangChain v1.x)
from langchain_core.messages import AIMessage, ToolMessage, SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI

# Import Gradio Client components
from gradio_client import Client, handle_file

# Import AgentLens for local observability and monitoring
import agentlens
from agentlens import monitor

load_dotenv()


class CropPredictionService:
    """
    A service that wraps the selva1909/Crop-Prediction Hugging Face Space API.
    Maintains a single Gradio Client session across multiple tool calls to preserve
    the stateful session memory on the remote server.
    """
    def __init__(self, src: str = "selva1909/Crop-Prediction"):
        self.src = src
        print(f"[Service] Connecting to Hugging Face space: {src}...")
        self.client = Client(src)
        print(f"[Service] Connected successfully! Session Hash: {self.client.session_hash}")

    def identify_crop(self, image_path: str) -> str:
        """
        Uploads an image to the HF Space and invokes the crop identification model.
        Updates the session's crop_state variable.
        """
        if not os.path.exists(image_path):
            agentlens.log_tool("identify_crop", args={"image_path": image_path}, error="FileNotFoundError")
            raise FileNotFoundError(f"Local crop image not found at: {image_path}")
            
        print(f"[Service] Uploading and identifying image at: {image_path}...")
        try:
            # Use handle_file to automatically upload and resolve file data validation
            result = self.client.predict(
                image_file=handle_file(image_path),
                api_name="/identify_crop"
            )
            agentlens.log_tool("identify_crop", args={"image_path": image_path}, result=result)
            return result
        except Exception as e:
            agentlens.log_tool("identify_crop", args={"image_path": image_path}, error=e)
            raise

    def ask_farming_advice(self, message: str) -> str:
        """
        Sends a message to the chatbot on the HF Space.
        The chatbot uses the crop_state stored in the session memory to answer.
        """
        print(f"[Service] Requesting farming advice for message: '{message}'...")
        try:
            history, _ = self.client.predict(
                message=message,
                history=[], # history is handled statefully in the server session
                api_name="/chat_ui"
            )
            
            # The latest response message is at the end of the history list: [ [user_msg, bot_reply], ... ]
            if history and len(history) > 0:
                latest_turn = history[-1]
                bot_reply = latest_turn[1]
                agentlens.log_tool("ask_farming_advice", args={"message": message}, result=bot_reply)
                return bot_reply
            
            agentlens.log_tool("ask_farming_advice", args={"message": message}, result="No response received")
            return "No response received from the farming advisor."
        except Exception as e:
            agentlens.log_tool("ask_farming_advice", args={"message": message}, error=e)
            raise



class CropFarmingAgent:
    """
    A custom LangChain Agent runner (compatible with LangChain v1.x) that orchestrates 
    the stateful CropPredictionService tools using a LLM model.
    """
    def __init__(self, service: CropPredictionService, model_name: str = "gpt-4o-mini", temperature: float = 0.2):
        self.service = service
        self.history = []
        
        # Map tool names to actual functions
        self.tools = {
            "identify_crop": self.service.identify_crop,
            "ask_farming_advice": self.service.ask_farming_advice
        }
        
        # Define OpenAI-style Tool Schemas
        self.tool_schemas = [
            {
                "type": "function",
                "function": {
                    "name": "identify_crop",
                    "description": "Uploads and identifies a crop/plant leaf image using its absolute local file path.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "image_path": {
                                "type": "string",
                                "description": "The absolute local file path to the crop image."
                            }
                        },
                        "required": ["image_path"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "ask_farming_advice",
                    "description": "Asks questions about the identified crop (disease diagnosis, care, treatments, watering).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "message": {
                                "type": "string",
                                "description": "The specific question about the crop."
                            }
                        },
                        "required": ["message"]
                    }
                }
            }
        ]
        
        # Configure LLM (with API key check)
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("[Agent] WARNING: OPENAI_API_KEY not found in environment. Running in mock/dry-run mode.")
            self.llm = None
        else:
            llm_base = ChatOpenAI(model=model_name, temperature=temperature)
            self.llm = llm_base.bind_tools(self.tool_schemas)

    def run(self, user_input: str) -> str:
        """
        Executes a single step or multi-step tool call agent loop for user queries.
        """
        with agentlens.trace_workflow("crop-prediction-workflow"):
            with agentlens.trace_agent("crop-farming-assistant"):
                print(f"\n[Agent] Received Input: '{user_input}'")
                self.history.append(HumanMessage(content=user_input))
                
                # Define System message
                system_prompt = (
                    "You are an expert Agricultural Agent. Your goal is to help users identify "
                    "plant crops from images and provide precise farming advice.\n\n"
                    "Workflow:\n"
                    "1. If the user provides a plant crop image, use the `identify_crop` tool to identify it first.\n"
                    "2. Once identified, use `ask_farming_advice` to resolve the user's questions about that crop.\n"
                    "3. Answer the user clearly, referencing the tool outputs."
                )
                
                # Construct current messages list
                messages = [SystemMessage(content=system_prompt)] + self.history
                
                # Handle execution if LLM API key is missing (Mock runner)
                if not self.llm:
                    return self._run_mock(user_input)

                # Call LLM with tool binding
                response = self.llm.invoke(messages)
                
                # Agent execution loop for tool calls
                while response.tool_calls:
                    # Append AI tool call request message
                    messages.append(response)
                    self.history.append(response)
                    
                    for tool_call in response.tool_calls:
                        name = tool_call["name"]
                        args = tool_call["args"]
                        tool_call_id = tool_call["id"]
                        
                        print(f"[Agent] Invoking tool '{name}' with arguments: {args}...")
                        
                        if name in self.tools:
                            try:
                                tool_result = self.tools[name](**args)
                            except Exception as err:
                                tool_result = f"Error executing tool {name}: {str(err)}"
                        else:
                            tool_result = f"Tool '{name}' is not supported."
                        
                        print(f"[Agent] Tool response: {tool_result}")
                        
                        # Append Tool response message
                        tool_msg = ToolMessage(content=tool_result, tool_call_id=tool_call_id)
                        messages.append(tool_msg)
                        self.history.append(tool_msg)
                    
                    # Re-invoke LLM to parse the tool output and decide next steps
                    response = self.llm.invoke(messages)

                # Final answer text
                final_answer = response.content
                self.history.append(AIMessage(content=final_answer))
                return final_answer


    def _run_mock(self, user_input: str) -> str:
        """
        Mock execution runner when no OpenAI API Key is present.
        Simulates tool calls and provides answers to show flow logic.
        """
        print("[Agent] [Mock] Analyzing user input...")
        # Simple heuristic to simulate tool calls
        if "bus.png" in user_input or "image" in user_input.lower() or ".png" in user_input or ".jpg" in user_input:
            image_path = "C:/Users/selva/.gemini/antigravity-cli/brain/3947f502-fd95-4843-824a-bf998921fb82/scratch/bus.png"
            # Call tool
            tool_result = self.service.identify_crop(image_path)
            self.history.append(AIMessage(content=f"I've invoked the identify_crop tool on '{image_path}'. Output: {tool_result}"))
            
            # Call chatbot tool automatically next
            chat_result = self.service.ask_farming_advice("Why did you say it is a bus?")
            self.history.append(AIMessage(content=chat_result))
            return f"Mock identification output:\n{tool_result}\n\nFarming advice:\n{chat_result}"
        else:
            chat_result = self.service.ask_farming_advice(user_input)
            self.history.append(AIMessage(content=chat_result))
            return chat_result


if __name__ == "__main__":
    print("=== Crop Prediction Stateful LangChain Agent ===")
    
    # Start AgentLens monitoring
    print("[AgentLens] Starting auto-patch and trace monitoring...")
    monitor.start(project="crop-prediction-agent")
    agentlens.init(project="crop-prediction-agent")
    
    # 1. Initialize remote service
    try:
        service = CropPredictionService()
    except Exception as e:
        print("Failed to initialize CropPredictionService:", e)
        sys.exit(1)
        
    # 2. Initialize Agent
    agent = CropFarmingAgent(service)
    
    # 3. Perform internal test using bus.png
    print("\n--- Running Internal Agent Test ---")
    test_image_input = "Identify the crop in this image: C:/Users/selva/.gemini/antigravity-cli/brain/3947f502-fd95-4843-824a-bf998921fb82/scratch/bus.png"
    agent_output = agent.run(test_image_input)
    print("\n--- Agent Final Response ---")
    print(agent_output)
    
    # Stop monitor to flush all traces
    monitor.stop()
    print("[AgentLens] Monitoring stopped. Traces successfully written to local SQLite database under .agentlens/agentlens.db")

