python ./Multiple-choice/run_mc_no_trainer.py \
  --do_train \
  --do_eval \
  --dataset_name ./preprocessed_data \
  --model_name_or_path hfl/chinese-macbert-large \
  --max_seq_length 512 \
  --per_device_train_batch_size 2 \
  --per_device_eval_batch_size 2 \
  --gradient_accumulation_steps 32 \
  --learning_rate 3e-5 \
  --weight_decay 1e-4 \
  --num_train_epochs 2 \
  --checkpointing_steps epoch \
  --output_dir ./Results/multiple_choice/chinese-macbert-large

python ./Question-answering/run_qa_no_trainer.py \
  --do_train \
  --do_eval \
  --dataset_name ./preprocessed_data \
  --model_name_or_path hfl/chinese-macbert-large \
  --max_seq_length 512 \
  --per_device_train_batch_size 8 \
  --per_device_eval_batch_size 8 \
  --gradient_accumulation_steps 8 \
  --learning_rate 3e-5 \
  --num_train_epochs 5 \
  --checkpointing_steps epoch \
  --output_dir ./Results/question_answering/chinese-macbert-large

python ./End2End/run_qa_no_trainer.py \
  --do_train \
  --do_eval \
  --do_draw \
  --dataset_name ./e2e_processed_data \
  --model_name_or_path hfl/chinese-macbert-large \
  --max_seq_length 512 \
  --per_device_train_batch_size 8 \
  --per_device_eval_batch_size 8 \
  --gradient_accumulation_steps 8 \
  --learning_rate 3e-5 \
  --num_train_epochs 2 \
  --checkpointing_steps epoch \
  --output_dir ./Results/end2end/chinese-macbert-large
  