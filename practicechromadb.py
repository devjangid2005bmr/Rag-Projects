import practicechromadb

import chromadb

client = chromadb.PersistentClient(
    path="./vector_db"
)

collection = client.get_or_create_collection(
    name="windfarm"
)

collection.add(
    ids=["T01_001"],

    documents=[
        "Turbine T01 temperature is above normal"
    ],

    metadatas=[
        {
            "turbine_id": "T01",
            "category": "temperature",
            "severity": "high"
        }
    ]
)

results = collection.query(
    query_texts=[
        "Why is turbine temperature high?"
    ],
    n_results=3
)

print(results["documents"])