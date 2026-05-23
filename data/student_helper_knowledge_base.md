# Student Helper Knowledge Base

## Lab 0: RAG System Creation
Lab 0 is an optional alternative to Lab 1. The goal is to build a retrieval-augmented generation system. A RAG system retrieves relevant documents from an external knowledge base and uses the retrieved context to answer user questions.

Main expected steps:
1. Choose a topic for the RAG system.
2. Retrieve or configure an OpenAI API key.
3. Create or retrieve a LangSmith API key.
4. Gather data for the knowledge base.
5. Build the retrieval pipeline.
6. Try memory chunking or another chunking strategy.
7. Push the code to GitHub.
8. Submit the GitHub link to Moodle.

Optional extra points can be earned by deploying the project as a backend API system and creating a simple user interface.

## Lab 1: Media Generation via Deep Learning Models
Lab 1 requires creating a deep learning model that generates custom data. Students should not use ready-made models through an API for Lab 1.

Available model options include:
- Variational Autoencoder
- Generative Adversarial Network
- Diffusion Model
- Transformer

Possible topics include:
- Image generation using a dataset such as CIFAR-10
- Voice generation
- Text generation
- Data augmentation for an imbalanced dataset

Lab 1 usually requires more machine learning work than Lab 0 because it includes model selection, training, dataset preparation, and evaluation.

## Recommended minimal project structure
A simple RAG project can contain:
- `data/`: files used as the knowledge base
- `lab0_student_helper_rag.ipynb`: notebook with explanations and code
- `app/streamlit_app.py`: simple interface
- `requirements.txt` and `requirements.lock`: dependencies
- `.env.example`: environment variables without secrets
- `README.md`: setup and submission guide

## Good RAG behavior
The assistant should:
- Answer using only retrieved context when possible.
- Say that it does not know if the answer is not in the documents.
- Provide source snippets or document references.
- Keep answers concise and useful.
- Avoid inventing requirements that are not present in the retrieved data.

## Example student questions
- What is Lab 0 about?
- Is Lab 0 compulsory?
- What API keys are needed?
- What files should be uploaded to GitHub?
- Which lab is easier, Lab 0 or Lab 1?
- What can be done for additional points?
