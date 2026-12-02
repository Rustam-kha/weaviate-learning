
import os
import uuid

import weaviate
import weaviate.classes as wvc

from weaviate.classes.init import Auth
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer


# ============================================
# 1. LOAD ENVIRONMENT VARIABLES
# ============================================

load_dotenv()

WEAVIATE_URL = os.getenv("WEAVIATE_URL")
WEAVIATE_API_KEY = os.getenv("WEAVIATE_API_KEY")

if not WEAVIATE_URL or not WEAVIATE_API_KEY:
    raise ValueError("Weaviate credentials missing in .env")


# ============================================
# 2. CONFIGURATION
# ============================================

COLLECTION_NAME = "LearningDocuments"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

NAMESPACE = uuid.NAMESPACE_DNS


# ============================================
# 3. CONNECT TO WEAVIATE
# ============================================

print("\nConnecting to Weaviate...")

client = weaviate.connect_to_weaviate_cloud(
    cluster_url=WEAVIATE_URL,
    auth_credentials=Auth.api_key(WEAVIATE_API_KEY)
)

if client.is_ready():
    print("Successfully connected to Weaviate!")
else:
    raise ConnectionError("Weaviate is not ready.")


try:

    # ========================================
    # 4. CREATE COLLECTION
    # ========================================

    print("\nChecking collection...")

    if client.collections.exists(COLLECTION_NAME):

        print("Collection already exists!")

        collection = client.collections.get(
            COLLECTION_NAME
        )

    else:

        print("Creating collection...")

        collection = client.collections.create(
            name=COLLECTION_NAME,

            vector_config=(
                wvc.config.Configure.Vectors.self_provided()
            ),

            properties=[
                wvc.config.Property(
                    name="text",
                    data_type=wvc.config.DataType.TEXT
                ),
                wvc.config.Property(
                    name="category",
                    data_type=wvc.config.DataType.TEXT
                )
            ]
        )

        print("Collection created successfully!")


    # ========================================
    # 5. LOAD EMBEDDING MODEL
    # ========================================

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded!")

    dimension = model.get_sentence_embedding_dimension()

    print("Embedding dimension:", dimension)


    # ========================================
    # 6. PREPARE DOCUMENTS
    # ========================================

    documents = [

        {
            "id": "doc1",
            "text": "Python is a programming language used in AI and machine learning.",
            "category": "Programming"
        },

        {
            "id": "doc2",
            "text": "LangChain helps developers build applications using large language models.",
            "category": "AI"
        },

        {
            "id": "doc3",
            "text": "Weaviate is a vector database used for semantic search and RAG applications.",
            "category": "Database"
        },

        {
            "id": "doc4",
            "text": "JavaScript is commonly used for frontend and backend web development.",
            "category": "Web Development"
        },

        {
            "id": "doc5",
            "text": "LangGraph is a framework for building stateful AI agent workflows.",
            "category": "AI"
        },

        {
            "id": "doc6",
            "text": "Retrieval augmented generation allows language models to answer questions using external documents.",
            "category": "RAG"
        },

        {
            "id": "doc7",
            "text": "Vector embeddings represent text as numerical arrays that capture semantic meaning.",
            "category": "Embeddings"
        }

    ]


    # ========================================
    # 7. GENERATE EMBEDDINGS
    # ========================================

    print("\nGenerating embeddings...")

    for doc in documents:

        embedding = model.encode(
            doc["text"],
            normalize_embeddings=True
        ).tolist()

        doc["embedding"] = embedding

    print(f"Generated {len(documents)} embeddings!")


    # ========================================
    # 8. INSERT DOCUMENTS INTO WEAVIATE
    # ========================================

    print("\nUploading documents...")

    for doc in documents:

        document_uuid = uuid.uuid5(
            NAMESPACE,
            doc["id"]
        )

        collection.data.insert(
            properties={
                "text": doc["text"],
                "category": doc["category"]
            },

            vector=doc["embedding"],

            uuid=document_uuid
        )

    print("Documents uploaded successfully!")


    # ========================================
    # 9. CHECK DATABASE STATISTICS
    # ========================================

    print("\nChecking stored documents...")

    result = collection.aggregate.over_all(
        total_count=True
    )

    print("Total stored documents:", result.total_count)


    # ========================================
    # 10. SEMANTIC SEARCH FUNCTION
    # ========================================

    def search_documents(query, limit=3):

        print("\nSearching:", query)

        query_embedding = model.encode(
            query,
            normalize_embeddings=True
        ).tolist()

        results = collection.query.near_vector(
            near_vector=query_embedding,
            limit=limit,
            return_metadata=wvc.query.MetadataQuery(
                distance=True
            )
        )

        print("\n========== SEARCH RESULTS ==========")

        if not results.objects:
            print("No matching documents found.")
            return

        for obj in results.objects:

            print("\nID:", obj.uuid)

            print(
                "Distance:",
                obj.metadata.distance
            )

            print(
                "Category:",
                obj.properties["category"]
            )

            print(
                "Text:",
                obj.properties["text"]
            )

        print("\n====================================")


    # ========================================
    # 11. INTERACTIVE SEARCH
    # ========================================

    print("\n====================================")
    print("       WEAVIATE SEARCH SYSTEM")
    print("====================================")

    print("Ask questions to search documents.")
    print("Type 'exit' to close.")

    while True:

        user_query = input(
            "\nEnter your question: "
        ).strip()

        if user_query.lower() == "exit":

            print("Application closed.")
            break

        if not user_query:
            print("Please enter a question.")
            continue

        try:

            search_documents(
                user_query,
                limit=3
            )

        except Exception as error:

            print("Search error:", error)


finally:

    # ========================================
    # 12. CLOSE CONNECTION
    # ========================================

    client.close()

    print("\nWeaviate connection closed.")
