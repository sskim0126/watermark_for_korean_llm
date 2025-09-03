CUDA_VISIBLE_DEVICES=0 python infer_konlp.py --use_sampling true --delta 0.0 --gamma 0.25&

sleep 1

CUDA_VISIBLE_DEVICES=1 python infer_konlp.py --use_sampling true --delta 1.0 --gamma 0.25&

sleep 1

CUDA_VISIBLE_DEVICES=2 python infer_konlp.py --use_sampling true --delta 2.0 --gamma 0.25&

sleep 1

CUDA_VISIBLE_DEVICES=3 python infer_konlp.py --use_sampling true --delta 5.0 --gamma 0.25&

sleep 1

CUDA_VISIBLE_DEVICES=0 python infer_konlp.py --use_sampling true --delta 10.0 --gamma 0.25&

sleep 1

CUDA_VISIBLE_DEVICES=1 python infer_konlp.py --use_sampling true --delta 0.0 --gamma 0.5&

sleep 1

CUDA_VISIBLE_DEVICES=2 python infer_konlp.py --use_sampling true --delta 1.0 --gamma 0.5&

sleep 1

CUDA_VISIBLE_DEVICES=3 python infer_konlp.py --use_sampling true --delta 2.0 --gamma 0.5&

sleep 1

CUDA_VISIBLE_DEVICES=0 python infer_konlp.py --use_sampling true --delta 5.0 --gamma 0.5&

sleep 1

CUDA_VISIBLE_DEVICES=1 python infer_konlp.py --use_sampling true --delta 10.0 --gamma 0.5&

sleep 1

CUDA_VISIBLE_DEVICES=2 python infer_konlp.py --use_sampling true --delta 0.0 --gamma 0.75&

sleep 1

CUDA_VISIBLE_DEVICES=3 python infer_konlp.py --use_sampling true --delta 1.0 --gamma 0.75;

sleep 1

CUDA_VISIBLE_DEVICES=0 python infer_konlp.py --use_sampling true --delta 2.0 --gamma 0.75&

sleep 1

CUDA_VISIBLE_DEVICES=1 python infer_konlp.py --use_sampling true --delta 5.0 --gamma 0.75&

sleep 1

CUDA_VISIBLE_DEVICES=2 python infer_konlp.py --use_sampling true --delta 10.0 --gamma 0.75&

sleep 1

CUDA_VISIBLE_DEVICES=3 python infer_konlp.py --use_sampling false --n_beams 1 --delta 0.0 --gamma 0.5&

sleep 1

CUDA_VISIBLE_DEVICES=0 python infer_konlp.py --use_sampling false --n_beams 1 --delta 0.5 --gamma 0.5&

sleep 1

CUDA_VISIBLE_DEVICES=1 python infer_konlp.py --use_sampling false --n_beams 1 --delta 1.0 --gamma 0.5&

sleep 1

CUDA_VISIBLE_DEVICES=2 python infer_konlp.py --use_sampling false --n_beams 1 --delta 2.0 --gamma 0.5&

sleep 1

CUDA_VISIBLE_DEVICES=3 python infer_konlp.py --use_sampling false --n_beams 1 --delta 5.0 --gamma 0.5&

sleep 1

CUDA_VISIBLE_DEVICES=0 python infer_konlp.py --use_sampling false --n_beams 1 --delta 10.0 --gamma 0.5&

sleep 1

CUDA_VISIBLE_DEVICES=1 python infer_konlp.py --use_sampling false --n_beams 4 --delta 0.0 --gamma 0.5&

sleep 1

CUDA_VISIBLE_DEVICES=2 python infer_konlp.py --use_sampling false --n_beams 4 --delta 0.5 --gamma 0.5&

sleep 1

CUDA_VISIBLE_DEVICES=3 python infer_konlp.py --use_sampling false --n_beams 4 --delta 1.0 --gamma 0.5;

sleep 1

CUDA_VISIBLE_DEVICES=0 python infer_konlp.py --use_sampling false --n_beams 4 --delta 2.0 --gamma 0.5&

sleep 1

CUDA_VISIBLE_DEVICES=1 python infer_konlp.py --use_sampling false --n_beams 4 --delta 5.0 --gamma 0.5&

sleep 1

CUDA_VISIBLE_DEVICES=2 python infer_konlp.py --use_sampling false --n_beams 4 --delta 10.0 --gamma 0.5&

sleep 1

CUDA_VISIBLE_DEVICES=3 python infer_konlp.py --use_sampling false --n_beams 8 --delta 0.0 --gamma 0.5&

sleep 1

CUDA_VISIBLE_DEVICES=0 python infer_konlp.py --use_sampling false --n_beams 8 --delta 0.5 --gamma 0.5&

sleep 1

CUDA_VISIBLE_DEVICES=1 python infer_konlp.py --use_sampling false --n_beams 8 --delta 1.0 --gamma 0.5&

sleep 1

CUDA_VISIBLE_DEVICES=2 python infer_konlp.py --use_sampling false --n_beams 8 --delta 2.0 --gamma 0.5&

sleep 1

CUDA_VISIBLE_DEVICES=3 python infer_konlp.py --use_sampling false --n_beams 8 --delta 5.0 --gamma 0.5&

sleep 1

CUDA_VISIBLE_DEVICES=0 python infer_konlp.py --use_sampling false --n_beams 8 --delta 10.0 --gamma 0.5&

sleep 1