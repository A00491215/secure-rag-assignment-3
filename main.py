import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from langchain_community.embeddings import JinaEmbeddings

load_dotenv()

def load_documents():
    loader = PyPDFLoader("data/DH-Chapter2.pdf")
    return loader.load()

def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return splitter.split_documents(documents)

def main():
    print("Loading document...")
    docs = load_documents()

    print("Splitting document...")
    chunks = split_documents(docs)

    print("Creating embeddings...")
    embeddings = JinaEmbeddings(
        jina_api_key=os.getenv("JINA_API_KEY"),
        model_name="jina-embeddings-v2-base-en"
    )

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="chroma_db"
    )

    llm = ChatGoogleGenerativeAI(
        model="gemini-3-flash-preview",
        temperature=0.2
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )

    # Required Test Queries
    queries = [
        "What is Crosswalk guards?",
        "What to do if moving through an intersection with a green signal?",
        "What to do when approached by an emergency vehicle?"
    ]

    os.makedirs("output", exist_ok=True)

    with open("output/results.txt", "w", encoding="utf-8") as f:
        for query in queries:
            result = qa.invoke({"query": query})
            answer = result["result"]
            sources = result["source_documents"]

            f.write(f"QUESTION: {query}\n")
            f.write(f"ANSWER: {answer}\n")
            f.write("SOURCES:\n")

            for doc in sources:
                f.write(f"  - Page {doc.metadata.get('page', 'N/A')}\n")

            f.write("\n" + "="*50 + "\n\n")

    print("\nTest results saved to output/results.txt")

    # CLI Mode
    while True:
        query = input("\nAsk question (type exit to quit): ")
        if query.lower() == "exit":
            break

        result = qa.invoke({"query": query})
        print("\nAnswer:\n", result["result"])

        print("\nSource Pages:")
        for doc in result["source_documents"]:
            print(" - Page:", doc.metadata.get("page", "N/A"))

if __name__ == "__main__":
    main()
