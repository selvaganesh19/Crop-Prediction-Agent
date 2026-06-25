import os
import sys
from crop_agent import CropPredictionService, CropFarmingAgent

def main():
    print("==================================================")
    print("🌾 Stateful Crop Assistant - Interactive CLI Test")
    print("==================================================")
    
    # 1. Initialize Service & Agent
    try:
        service = CropPredictionService()
        agent = CropFarmingAgent(service)
    except Exception as e:
        print(f"Error initializing services: {e}")
        sys.exit(1)
        
    print("\n--- Test Instructions ---")
    print("Step 1: Provide a local image path of a crop to identify it.")
    print("        (Example image path: C:/Users/selva/.gemini/antigravity-cli/brain/3947f502-fd95-4843-824a-bf998921fb82/scratch/bus.png)")
    print("Step 2: Ask follow-up questions about care, watering, or diseases.")
    print("==================================================")
    
    # Step 1: Crop Identification
    image_path = input("\nEnter crop image path (or press Enter to skip): ").strip()
    if image_path:
        if not os.path.exists(image_path):
            print(f"❌ Error: File does not exist at {image_path}")
        else:
            query = f"Identify the crop in this image: {image_path}"
            print("\nRunning crop identification...")
            response = agent.run(query)
            print(f"\n[Agent Response]:\n{response}")
            
    # Step 2: Chat Interface
    print("\nStateful Chat Session active. Type 'exit' to quit.")
    while True:
        try:
            user_msg = input("\nAsk advisor > ").strip()
            if not user_msg:
                continue
            if user_msg.lower() == 'exit':
                print("Exiting interactive test. Goodbye!")
                break
                
            response = agent.run(user_msg)
            print(f"\n[Agent Response]:\n{response}")
        except KeyboardInterrupt:
            print("\nExiting interactive test.")
            break
        except Exception as e:
            print(f"\n❌ Error encountered during execution: {e}")

if __name__ == "__main__":
    main()
