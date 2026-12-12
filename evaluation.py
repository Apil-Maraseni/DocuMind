
ground_truth = {

    "Which machine learning algorithms were used in the project?": [
        7, 8, 9, 94, 95, 101, 102
    ],

    "What factors were used for landslide susceptibility mapping?": [
        71, 72, 73, 133
    ],

    "How was the dataset prepared for model training?": [
        91, 92, 93, 100, 105
    ],

    "What were the performance results of Random Forest and XGBoost?": [
        113, 114, 115, 116, 117, 118
    ],

    "What are the limitations of the proposed study?": [
        134, 135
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