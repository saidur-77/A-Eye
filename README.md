# A-Eye

A system design for an Electronic Travel Aid (ETA) which integrates the IWR6843AOP millimetre-wave sensor and Gemini-2.5 Pro LLM to implement object detection functionality for Visually Impaired Patients. The overall implementation has been divided into two parts: training and execution.

## Prerequisites

This project uses Gemini-2.5 Pro via VertexAI. You will need to set up the Google Cloud SDK and specify the required environment variables (in the server files) in a .env file.

The database used for Retrieval Augmented Generation (RAG) is Pinecone. You will need the set up a Pinecone key in the .env file.

The local backend server is implemented using Flask.

Finally, Langchain is used to handle the interactions between these services as well as the remaining API calls.

## Training

The training step involves the following: ![Training Flowchart](visuals/training_flow.png)

Firstly, place the big_data folder in the train folder. For each catergory of data (e.g. car), produce an vertical and horizontal azimuth, and RGB image and a depth image: ![Training Inputs](visuals/training_inputs.png)

The camera used for the RGB and Depth images in this system was the RealSense D435.

train/data_handling contains some ways scripts to convert from .npy files to .jpgs. The following scripts are available once the folder paths in the scripts have been changed accordingly:

```bash
# .npy to .jpg azimuth (horizontal and vertical)
python train/data-handling/npy_to_azimuth.py

# .npy to depth image
python train/data-handling/npy_to_depth.py

# .npy to RGB image
python train/data-handling/npy_to_rgb.py

# rename any files
python train/data-handling/rename_files.py
```

The next step is to send the processed data to the LLM in sequences of 3. The goal is to allow the LLM to make inferences between the sensor data and the ground truth (RGB and depth image). The LLM will return a piece of analysis for each sequence of 3 which will be stored in an all_summaries.jsonl file.

```bash
# Start the server to initialise connection with the LLM
python train/server/server.py

# Start the client with the folder to analyse
python train/client/client.py
```

## Execution

Once the all_summaries.jsonl file is ready, the execution step involves the following: ![Execution Flowchart](visuals/execution_flow.png)

Running the server script will initialise the Pinecone index and store the jsonl file as embeddings. This index can be accessed using a retriver which will fetch the 3 most relevant embeddings to the real-time graphs from the sensor.

```bash
# Start the server to: set up the database and initialise connection with the LLM
python execute/server/server.py
```

After that running the client script will first capture azimuth data using the mmWave sensor, process this into graphs and send these real-time graphs to Gemini in sequences of 3 for a RAG based analysis using the Pinecone database reference.

```bash
# Start the client to: capture data, process it into Azimuth graphs and send it to Gemini for interpretation
python execute/client/client.py
```
