import sys
import json

def load_json(json_file_path):
    with open(json_file_path, 'r') as json_file:
        content = json.load(json_file)
    return content

def store_json(dataset, json_file_path):
    with open(json_file_path, 'w') as json_file:
        json.dump(dataset, json_file, ensure_ascii=False, indent = 2)

def preprocess_dataset(dataset, context):
    processed_dataset = []
    for data in dataset:
        if "relevant" in data:
            prelen = sum([len(context[data["paragraphs"][i]]) + 1 for i in range(data["paragraphs"].index(data["relevant"]))])
            answer = {"text": [data["answer"]["text"]], "answer_start": [data["answer"]["start"] + prelen]}
        else:
            answer = {"text": [""], "answer_start": [0]}

        processed_data = {
            "id": data["id"], 
            "question": data["question"],
            "context": f"{context[data['paragraphs'][0]]} {context[data['paragraphs'][1]]} {context[data['paragraphs'][2]]} {context[data['paragraphs'][3]]}",
            "answer": answer
        }
        processed_dataset.append(processed_data)
    return processed_dataset

def store_dataset(context_path, dataset_path, preprocessed_dataset_path):
    context = load_json(context_path)
    dataset = load_json(dataset_path)
    new_dataset = preprocess_dataset(dataset, context)
    store_json(new_dataset, preprocessed_dataset_path)
        
if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("usage: python preprocess.py [context.json] [dataset.json] [preprocessed_dataset.json]")
    else:
        store_dataset(sys.argv[1], sys.argv[2], sys.argv[3])
