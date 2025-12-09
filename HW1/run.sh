PATH_TO_CONTEXT_JSON=$1
PATH_TO_TEST_JSON=$2
PATH_TO_PREDICTION_CSV=$3

python ./Preprocess/preprocess.py $PATH_TO_CONTEXT_JSON $PATH_TO_TEST_JSON $PATH_TO_TEST_JSON

python ./Multiple-choice/run_mc_no_trainer.py \
  --do_pred \
  --test_file $PATH_TO_TEST_JSON \
  --model_name_or_path ./Models/multiple_choice/chinese-macbert-large_2x32-weight-decay \
  --max_seq_length 512 \
  --per_device_test_batch_size 16 \
  --pred_output_path $PATH_TO_TEST_JSON \

python ./Question-answering/run_qa_no_trainer.py \
  --do_pred \
  --test_file $PATH_TO_TEST_JSON \
  --model_name_or_path ./Models/question_answering/chinese-macbert-large_8x8 \
  --max_seq_length 512 \
  --max_answer_length 30 \
  --per_device_test_batch_size 64 \
  --pred_output_path $PATH_TO_PREDICTION_CSV
