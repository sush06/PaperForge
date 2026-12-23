def index(rows):
    result = {}
    for row in rows:
        uid, fields = row["id"], row["fields"]
        if not isinstance(uid, str) or not uid or uid in result:
            raise ValueError(f"Invalid or repeated ID: {uid}")
        if not isinstance(fields, dict) or not all(isinstance(v, str) for v in fields.values()):
            raise ValueError(f"Expected string fields for {uid}")
        result[uid] = {k: " ".join(v.casefold().split()) for k, v in fields.items()}
    return result


def score(truth, predictions):
    expected, actual = index(truth), index(predictions)
    if not expected or not all(expected.values()):
        raise ValueError("Expected nonempty reference documents")
    if actual.keys() - expected.keys():
        raise ValueError("Predictions contain unknown IDs")
    correct = exact = 0
    for uid, fields in expected.items():
        predicted = actual.get(uid, {})
        exact += fields == predicted
        correct += sum(predicted.get(k) == v for k, v in fields.items())
    denominator = sum(map(len, expected.values())) + sum(map(len, actual.values()))
    return {
        "documents": len(expected),
        "missing_documents": len(expected) - len(actual),
        "micro_f1": 2 * correct / denominator,
        "document_exact_match": exact / len(expected),
    }
