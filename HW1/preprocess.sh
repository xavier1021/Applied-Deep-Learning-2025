PATH_TO_DATASET=$1
mkdir preprocessed_data

python ./Preprocess/preprocess.py \
    $PATH_TO_DATASET/context.json \
    $PATH_TO_DATASET/train.json \
    preprocessed_data/train.json \

python ./Preprocess/preprocess.py \
    $PATH_TO_DATASET/context.json \
    $PATH_TO_DATASET/valid.json \
    preprocessed_data/valid.json \

python ./Preprocess/preprocess.py \
    $PATH_TO_DATASET/context.json \
    $PATH_TO_DATASET/test.json \
    preprocessed_data/test.json \

mkdir e2e_processed_data

python ./Preprocess/e2e_preprocess.py \
    $PATH_TO_DATASET/context.json \
    $PATH_TO_DATASET/train.json \
    e2e_processed_data/train.json \

python ./Preprocess/e2e_preprocess.py \
    $PATH_TO_DATASET/context.json \
    $PATH_TO_DATASET/valid.json \
    e2e_processed_data/valid.json \

python ./Preprocess/e2e_preprocess.py \
    $PATH_TO_DATASET/context.json \
    $PATH_TO_DATASET/test.json \
    e2e_processed_data/test.json \