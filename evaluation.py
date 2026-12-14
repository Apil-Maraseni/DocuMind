
ground_truth = {
    "Which algorithms were implemented for landslide susceptibility mapping, and how do Random Forest and XGBoost work?": [
        45, 46,
        98, 99, 100, 101, 102, 103,
        107, 108, 109, 110, 111
    ],

    "What factors were used for landslide susceptibility mapping?": [
        71, 72,
        73, 74, 76, 78, 80,
        82, 84, 86, 88, 89, 90
    ],

    "How was the dataset prepared for model training?": [
        71, 72,
        91, 92, 93, 94, 95, 96, 97,
        118, 119
    ],

    "What were the performance results of Random Forest and XGBoost?": [
        6, 7,
        120, 121, 122, 123, 124, 128
    ],

    "What are the limitations of the proposed study?": [
        140, 141
    ]

}

def precision_at_k(retrieved_indices, relevant_indices, k=5):

    retrieved_top_k = retrieved_indices[:k]

    relevant_retrieved = sum(
        index in relevant_indices
        for index in retrieved_top_k
    )

    return relevant_retrieved / k

def recall_at_k(retrieved_indices, relevant_indices, k=5):

    retrieved_top_k = retrieved_indices[:k]

    relevant_retrieved = sum(
        index in relevant_indices
        for index in retrieved_top_k
    )

    return relevant_retrieved / len(relevant_indices)

def reciprocal_rank(retrieved_indices, relevant_indices, k=5):

    retrieved_top_k = retrieved_indices[:k]

    for rank, index in enumerate(retrieved_top_k, start=1):

        if index in relevant_indices:
            return 1 / rank

    return 0.0