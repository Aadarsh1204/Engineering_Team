#!/usr/bin/env python
import sys
import warnings
import os
from datetime import datetime

from engineering_team.crew import EngineeringTeam

warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")

# Create output directory if it doesn't exist
os.makedirs('output', exist_ok=True)

requirements = """
Build an Image Captioning System using a CNN-LSTM architecture.

1. Backend ({module_name}):
   - Use 'torchvision.models' to load a pre-trained ResNet (e.g., ResNet50).
   - Implement an 'EncoderCNN' class: Remove the final classification layer and use the intermediate feature vectors as image embeddings.
   - Implement a 'DecoderRNN' class: Use an LSTM-based architecture that receives the image embeddings and generates captions word-by-word.
   - The main class '{class_name}' must coordinate these two. 
   - Note: Since this requires training, the 'generate_caption' method should include a clear comment that it uses the architecture provided, even if weights are randomized for this demo.

2. Frontend (app.py):
   - A Gradio interface with an Image input (type='pil') and a Textbox output.
   - It must call the '{class_name}' from '{module_name}'.

3. Testing:
   - Ensure the unit tests verify the shapes of the tensors coming out of the Encoder.
"""

module_name = "captionGenerator"
class_name = "CaptionGenerator"
module_base_name = "captionGenerator"


def run():
    """
    Run the research crew.
    """
    inputs = {
        'requirements': requirements,
        'module_name': module_name,
        'class_name': class_name,
        'module_base_name': module_base_name
    }

    # Create and run the crew
    result = EngineeringTeam().crew().kickoff(inputs=inputs)


if __name__ == "__main__":
    run()