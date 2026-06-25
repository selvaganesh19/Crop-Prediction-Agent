import os
import sys
import gradio as gr
from crop_agent import CropPredictionService, CropFarmingAgent

# Initialize Crop Prediction Service & Agent
try:
    print("[UI] Connecting to Crop Prediction Service...")
    service = CropPredictionService()
    agent = CropFarmingAgent(service)
except Exception as e:
    print(f"Error initializing agent service: {e}")
    sys.exit(1)

# Custom CSS for modern glassmorphism aesthetic and dark mode styling
custom_css = """
body {
    background-color: #0b0f19;
    color: #f3f4f6;
    font-family: 'Inter', system-ui, -apple-system, sans-serif;
}
.gradio-container {
    background: radial-gradient(circle at top left, #111827, #0b0f19) !important;
    border-radius: 12px;
    padding: 24px !important;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5) !important;
}
h1 {
    color: #34d399 !important;
    font-weight: 800 !important;
    font-size: 2.2rem !important;
    text-align: center;
    margin-bottom: 0.5rem !important;
    text-shadow: 0 0 10px rgba(52, 211, 153, 0.2);
}
.subtitle {
    text-align: center;
    color: #9ca3af;
    margin-bottom: 2rem;
    font-size: 1.1rem;
}
.btn-primary {
    background: linear-gradient(135deg, #10b981, #059669) !important;
    color: white !important;
    border: none !important;
    font-weight: 600 !important;
    transition: all 0.3s ease !important;
}
.btn-primary:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 15px rgba(16, 185, 129, 0.4) !important;
}
.chat-window {
    border: 1px solid #1f2937 !important;
    background-color: #111827 !important;
    border-radius: 8px !important;
}
"""

def handle_ui_identify(image_path):
    """
    Handler called when the user clicks 'Identify Crop'.
    Runs the agent with the identify prompt and returns the result.
    """
    if not image_path:
        return "❌ Please upload an image first."
    
    # We pass the image path query to the agent
    query = f"Identify the crop in this image: {image_path}"
    print(f"[UI] Running identification query: {query}")
    try:
        response = agent.run(query)
        return response
    except Exception as e:
        return f"❌ Error during identification: {str(e)}"

def handle_ui_chat(message, chat_history):
    """
    Handler called when the user sends a message in the chat component.
    """
    if not message:
        return "", chat_history
        
    print(f"[UI] User message: {message}")
    try:
        # Run agent with the message
        reply = agent.run(message)
        chat_history.append((message, reply))
        return "", chat_history
    except Exception as e:
        chat_history.append((message, f"❌ Error: {str(e)}"))
        return "", chat_history

# Setup the theme and layout
theme = gr.themes.Soft(
    primary_hue="emerald",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui"]
).set(
    body_background_fill="#0b0f19",
    block_background_fill="#111827",
    block_border_width="1px",
    block_border_color="#1f2937",
    button_primary_background_fill="linear-gradient(135deg, #10b981, #059669)",
    button_primary_background_fill_hover="linear-gradient(135deg, #059669, #047857)"
)

with gr.Blocks(theme=theme, css=custom_css, title="Crop Prediction Assistant") as demo:
    gr.Markdown("# 🌾 Crop Prediction & Farming Agent Assistant")
    gr.Markdown("<p class='subtitle'>Stateful plant disease identification and chat assistant Powered by LangChain & AgentLens</p>")
    
    with gr.Row():
        # Left Column: Image Upload & Identification Result
        with gr.Column(scale=1):
            gr.Markdown("### 📷 Step 1: Upload Crop Leaf")
            image_input = gr.Image(
                type="filepath", 
                label="Crop/Plant Leaf Photo",
                elem_id="image-picker"
            )
            identify_btn = gr.Button("🔍 Identify Crop", variant="primary", elem_classes="btn-primary")
            
            gr.Markdown("### 📝 Identification Summary")
            summary_output = gr.Textbox(
                label="Diagnosis Report", 
                placeholder="Identification results will appear here...",
                lines=8,
                interactive=False
            )
            
        # Right Column: Interactive Chat Bot
        with gr.Column(scale=1.5):
            gr.Markdown("### 💬 Step 2: Chat with Agricultural Advisor")
            chatbot = gr.Chatbot(
                label="Advice Session", 
                height=450,
                elem_classes="chat-window"
            )
            with gr.Row():
                chat_msg = gr.Textbox(
                    placeholder="Ask about care, watering, fertilizers, or diseases...",
                    scale=4
                )
                send_btn = gr.Button("Send", variant="primary", scale=1, elem_classes="btn-primary")
                
    # Event Handlers
    identify_btn.click(
        fn=handle_ui_identify,
        inputs=[image_input],
        outputs=[summary_output]
    )
    
    send_btn.click(
        fn=handle_ui_chat,
        inputs=[chat_msg, chatbot],
        outputs=[chat_msg, chatbot]
    )
    
    chat_msg.submit(
        fn=handle_ui_chat,
        inputs=[chat_msg, chatbot],
        outputs=[chat_msg, chatbot]
    )

if __name__ == "__main__":
    # Launch UI locally on default port 7860
    demo.launch(server_name="127.0.0.1", server_port=7860)
