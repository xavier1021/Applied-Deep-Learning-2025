BASE_MODEL_PATH=$1
PEFT_PATH=$2
TEST_DATA_PATH=$3
OUTPUT_PATH=$4

python run.py \
  --base_model_path $BASE_MODEL_PATH \
  --peft_path $PEFT_PATH \
  --test_data_path $TEST_DATA_PATH \
  --output_path $OUTPUT_PATH