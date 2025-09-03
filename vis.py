# coding=utf-8
# Copyright 2023 Authors of "A Watermark for Large Language Models" 
# available at https://arxiv.org/abs/2301.10226
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import argparse
from argparse import Namespace
from pprint import pprint
from functools import partial

import numpy # for gradio hot reload
import gradio as gr

import torch
import math

from transformers import (AutoTokenizer,
                          AutoModelForSeq2SeqLM,
                          AutoModelForCausalLM,
                          LogitsProcessorList,
                          PreTrainedTokenizerFast,
                          GPT2LMHeadModel)

from watermark_processor import WatermarkLogitsProcessor, WatermarkDetector

from datasets import load_dataset, Dataset

from tqdm import tqdm



def str2bool(v):
    """Util function for user friendly boolean flag args"""
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def parse_args():
    """Command line argument specification"""

    parser = argparse.ArgumentParser(description="A minimum working example of applying the watermark to any LLM that supports the huggingface 🤗 `generate` API")

    parser.add_argument(
        "--run_gradio",
        type=str2bool,
        default=False,
        help="Whether to launch as a gradio demo. Set to False if not installed and want to just run the stdout version.",
    )
    parser.add_argument(
        "--demo_public",
        type=str2bool,
        default=False,
        help="Whether to expose the gradio demo to the internet.",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="facebook/opt-6.7b",
        help="Main model, path to pretrained model or model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--prompt_max_length",
        type=int,
        default=None,
        help="Truncation length for prompt, overrides model config's max length field.",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=200,
        help="Maximmum number of new tokens to generate.",
    )
    parser.add_argument(
        "--generation_seed",
        type=int,
        default=123,
        help="Seed for setting the torch global rng prior to generation.",
    )
    parser.add_argument(
        "--use_sampling",
        type=str2bool,
        default=True,
        help="Whether to generate using multinomial sampling.",
    )
    parser.add_argument(
        "--sampling_temp",
        type=float,
        default=0.7,
        help="Sampling temperature to use when generating using multinomial sampling.",
    )
    parser.add_argument(
        "--n_beams",
        type=int,
        default=1,
        help="Number of beams to use for beam search. 1 is normal greedy decoding",
    )
    parser.add_argument(
        "--use_gpu",
        type=str2bool,
        default=True,
        help="Whether to run inference and watermark hashing/seeding/permutation on gpu.",
    )
    parser.add_argument(
        "--seeding_scheme",
        type=str,
        default="simple_1",
        help="Seeding scheme to use to generate the greenlists at each generation and verification step.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.25,
        help="The fraction of the vocabulary to partition into the greenlist at each generation and verification step.",
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=2.0,
        help="The amount/bias to add to each of the greenlist token logits before each token sampling step.",
    )
    parser.add_argument(
        "--normalizers",
        type=str,
        default="",
        help="Single or comma separated list of the preprocessors/normalizer names to use when performing watermark detection.",
    )
    parser.add_argument(
        "--ignore_repeated_bigrams",
        type=str2bool,
        default=False,
        help="Whether to use the detection method that only counts each unqiue bigram once as either a green or red hit.",
    )
    parser.add_argument(
        "--detection_z_threshold",
        type=float,
        default=4.0,
        help="The test statistic threshold for the detection hypothesis test.",
    )
    parser.add_argument(
        "--select_green_tokens",
        type=str2bool,
        default=True,
        help="How to treat the permuation when selecting the greenlist tokens at each step. Legacy is (False) to pick the complement/reds first.",
    )
    parser.add_argument(
        "--skip_model_load",
        type=str2bool,
        default=False,
        help="Skip the model loading to debug the interface.",
    )
    parser.add_argument(
        "--seed_separately",
        type=str2bool,
        default=True,
        help="Whether to call the torch seed function before both the unwatermarked and watermarked generate calls.",
    )
    parser.add_argument(
        "--load_fp16",
        type=str2bool,
        default=False,
        help="Whether to run model in float16 precsion.",
    )
    args = parser.parse_args()
    return args


def tokenize_and_truncate(example: str,
                          completion_length: int = None,
                          prompt_length: int = None,
                          tokenizer = None,
                          model_max_seq_len: int = 1024,
                          device='cuda'):
    """take hf dataset entry and preprocess it for completion by a model"""
    # tokenize
    inputs = tokenizer.encode(example, return_tensors="pt", add_special_tokens=True, truncation=True, max_length=model_max_seq_len-200).to(device)

    if (completion_length is not None) and (prompt_length is None):
        # leave at least one token as prefix # FIXME I think plus 1 since 0 is start tok
        slice_length = min(inputs.shape[1]-1, completion_length)
    elif (prompt_length is not None) and (completion_length is None):
        desired_comp_len = (inputs.shape[1]-1) - prompt_length
        slice_length = desired_comp_len if desired_comp_len > 0 else 0
    else:
        raise ValueError((f"Can only tokenize and truncate based on either the desired prompt length or desired completion length,",
                          f" but got completion_length:{completion_length},prompt_length:{prompt_length}"))

    # truncate
    inputs, labels = inputs[:,:inputs.shape[1]-slice_length], inputs[:,inputs.shape[1]-slice_length:]
    
    return inputs, labels

def load_model(args):
    """Load and return the model and tokenizer"""

    args.is_seq2seq_model = any([(model_type in args.model_name_or_path) for model_type in ["t5","T0"]])
    args.is_decoder_only_model = any([(model_type in args.model_name_or_path) for model_type in ["gpt","opt","bloom"]])
    if args.is_seq2seq_model:
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name_or_path)
    elif args.is_decoder_only_model:
        if args.load_fp16:
            model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path,torch_dtype=torch.float16, device_map='auto')
        else:
            # model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path)
            tokenizer = AutoTokenizer.from_pretrained("skt/kogpt2-base-v2",
                bos_token='</s>', eos_token='</s>', unk_token='<unk>',
                pad_token='<pad>', mask_token='<mask>'
            )
            model = AutoModelForCausalLM.from_pretrained('skt/kogpt2-base-v2')
            _ = model.eval()
    else:
        raise ValueError(f"Unknown model type: {args.model_name_or_path}")

    if args.use_gpu:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if args.load_fp16: 
            pass
        else: 
            model = model.to(device)
    else:
        device = "cpu"
    model.eval()

    # tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)

    return model, tokenizer, device

def generate(input_tokens, args, model=None, device=None, tokenizer=None):
    """Instatiate the WatermarkLogitsProcessor according to the watermark parameters
       and generate watermarked text by passing it to the generate method of the model
       as a logits processor. """
    
    # print(f"Generating with {args}")

    watermark_processor = WatermarkLogitsProcessor(vocab=list(tokenizer.get_vocab().values()),
                                                    gamma=args.gamma,
                                                    delta=args.delta,
                                                    seeding_scheme=args.seeding_scheme,
                                                    select_green_tokens=args.select_green_tokens)

    gen_kwargs = dict(max_new_tokens=args.max_new_tokens,
                        repetition_penalty=2.0,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                        bos_token_id=tokenizer.bos_token_id,
                        use_cache=True)


    if args.use_sampling:
        gen_kwargs.update(dict(
            do_sample=True, 
            top_k=0,
            temperature=args.sampling_temp
        ))
    else:
        gen_kwargs.update(dict(
            num_beams=args.n_beams
        ))

    # generate_without_watermark = partial(
    #     model.generate,
    #     **gen_kwargs
    # )
    # generate_with_watermark = partial(
    #     model.generate,
    #     logits_processor=LogitsProcessorList([watermark_processor]), 
    #     **gen_kwargs
    # )
    if args.prompt_max_length:
        pass
    elif hasattr(model.config,"max_position_embedding"):
        args.prompt_max_length = model.config.max_position_embeddings-args.max_new_tokens
    else:
        # args.prompt_max_length = 2048-args.max_new_tokens
        args.prompt_max_length = 1024-args.max_new_tokens

    # tokd_input = tokenizer(prompt, return_tensors="pt", add_special_tokens=True, truncation=True, max_length=args.prompt_max_length).to(device)

    torch.manual_seed(args.generation_seed)
    # output_without_watermark = generate_without_watermark(**tokd_input)
    output_without_watermark = model.generate(input_tokens, **gen_kwargs)

    # optional to seed before second generation, but will not be the same again generally, unless delta==0.0, no-op watermark
    if args.seed_separately: 
        torch.manual_seed(args.generation_seed)
    # output_with_watermark = generate_with_watermark(**tokd_input)
    output_with_watermark = model.generate(input_tokens, logits_processor=LogitsProcessorList([watermark_processor]), **gen_kwargs)

    if args.is_decoder_only_model:
        # need to isolate the newly generated tokens
        output_without_watermark = output_without_watermark[:,input_tokens.shape[-1]:]
        output_with_watermark = output_with_watermark[:,input_tokens.shape[-1]:]

    # decoded_output_without_watermark = tokenizer.batch_decode(output_without_watermark, skip_special_tokens=True)[0]
    # decoded_output_with_watermark = tokenizer.batch_decode(output_with_watermark, skip_special_tokens=True)[0]
    decoded_output_without_watermark = tokenizer.batch_decode(output_without_watermark)[0]
    decoded_output_with_watermark = tokenizer.batch_decode(output_with_watermark)[0]   

    return (output_without_watermark,
            output_with_watermark,
            decoded_output_without_watermark, 
            decoded_output_with_watermark,
            args) 
            # decoded_output_with_watermark)

def format_names(s):
    """Format names for the gradio demo interface"""
    s=s.replace("num_tokens_scored","Tokens Counted (T)")
    s=s.replace("num_green_tokens","# Tokens in Greenlist")
    s=s.replace("green_fraction","Fraction of T in Greenlist")
    s=s.replace("z_score","z-score")
    s=s.replace("p_value","p value")
    s=s.replace("prediction","Prediction")
    s=s.replace("confidence","Confidence")
    return s

def list_format_scores(score_dict, detection_threshold):
    """Format the detection metrics into a gradio dataframe input format"""
    lst_2d = []
    # lst_2d.append(["z-score threshold", f"{detection_threshold}"])
    for k,v in score_dict.items():
        if k=='green_fraction': 
            lst_2d.append([format_names(k), f"{v:.1%}"])
        elif k=='confidence': 
            lst_2d.append([format_names(k), f"{v:.3%}"])
        elif isinstance(v, float): 
            lst_2d.append([format_names(k), f"{v:.3g}"])
        elif isinstance(v, bool):
            lst_2d.append([format_names(k), ("Watermarked" if v else "Human/Unwatermarked")])
        else: 
            lst_2d.append([format_names(k), f"{v}"])
    if "confidence" in score_dict:
        lst_2d.insert(-2,["z-score Threshold", f"{detection_threshold}"])
    else:
        lst_2d.insert(-1,["z-score Threshold", f"{detection_threshold}"])
    return lst_2d

def detect(input_text, args, device=None, tokenizer=None):
    """Instantiate the WatermarkDetection object and call detect on
        the input text returning the scores and outcome of the test"""
    watermark_detector = WatermarkDetector(vocab=list(tokenizer.get_vocab().values()),
                                        gamma=args.gamma,
                                        seeding_scheme=args.seeding_scheme,
                                        device=device,
                                        tokenizer=tokenizer,
                                        z_threshold=args.detection_z_threshold,
                                        normalizers=args.normalizers,
                                        ignore_repeated_bigrams=args.ignore_repeated_bigrams,
                                        select_green_tokens=args.select_green_tokens)
    if len(input_text)-1 > watermark_detector.min_prefix_len:
        score_dict, mask = watermark_detector.detect(input_text)
        # output = str_format_scores(score_dict, watermark_detector.z_threshold)
        output = list_format_scores(score_dict, watermark_detector.z_threshold)
    else:
        # output = (f"Error: string not long enough to compute watermark presence.")
        output = [["Error","string too short to compute metrics"]]
        output += [["",""] for _ in range(6)]
    return output, args, mask


def main(args):
    """Run a command line version of the generation and detection operations
        and optionally launch and serve the gradio demo"""
    # Initial arg processing and log
    args.normalizers = (args.normalizers.split(",") if args.normalizers else [])
    print(args)

    # dataset = load_dataset("daekeun-ml/naver-news-summarization-ko")["test"]["document"]

    if not args.skip_model_load:
        model, tokenizer, device = load_model(args)
    else:
        model, tokenizer, device = None, None, None
    
    print("Start!")
    input_texts = ["전기연구원 ‘낙뢰 행동요령’ 발표 “외출 삼가고 뾰족한 물체 피해야” 여름철에 집중되는 낙뢰 사고를 막기 위해서는 우산이나 골프채 낚싯대와 같은 뾰족한 물건을 머리 위로 드는 행동을 삼가야 한다. 바깥에 있을 경우 가까운 건물 안으로 빨리 이동해야 한다. 천둥과 번개를 일으키는 구름인 ‘뇌운’이 접근하는데도 부득이하게 이동해야 한다면 최대한 몸을 낮추고 짧은 보폭으로 달릴 필요가 있다. 한국전기연구원은 본격 장마철을 맞아 이 같은 내용의 ‘대국민 낙뢰 위험 예방 행동요령’을 발표했다. 기상청에 따르면 지난해 국내에서 12만4447회의 낙뢰가 발생했다. 2020년 8만2651회보다 51% 늘었다. 시기별로는 6∼8월에 전체 낙뢰의 71.5%가 집중됐다. 낙뢰는 뇌방전의 일종으로 뇌운이 품고 있는 전하가 땅으로 떨어져 방전하는 현상이다. 속도는 빛의 10분의 1 정도로 빠르며 전압은 약 1억 볼트 V 이상이다. 낙뢰가 지나가는 곳의 온도는 태양 표면보다 4배나 뜨거운 2만7000도에 달한다. 사람이 낙뢰를 맞으면 엄청난 전기 충격이 가해져 약 80%는 즉사하고 20%만 치료 후 생명을 건질 수 있다. 전기연구원 전기환경연구센터와 고전압시험실에 따르면 낙뢰가 발생하는 날을 가정해 실험한 결과 지면에서 더 높게 있거나 우산을 머리 위로 들고 있는 마네킹에서 낙뢰가 더 많이 발생한 것으로 나타났다. 이에 따라 낙뢰가 예상되거나 발생할 경우 가급적 외출을 삼가고 야외활동 중인 경우 나무나 가로등 전봇대 등 높고 뾰족한 구조물로부터 가급적 멀리 떨어져 있어야 한다. 또 길고 뾰족해서 낙뢰를 유발할 수 있는 물품은 높이 들지 말고 접거나 눕혀 놔야 한다. 밖에서는 가까운 건물 안으로 빨리 이동하고 부득이하게 뇌운이 접근하는데도 이동해야 한다면 최대한 몸을 낮추고 한쪽 발만 땅에 접촉하거나 짧은 보폭으로 달리는 것이 좋다. 운전 중이라면 안전한 곳에 자동차를 멈추고 차에서 내리지 말아야 한다. 자동차에 낙뢰가 내리칠 경우 순식간에 차체 외부를 거쳐 곧바로 타이어를 통해 땅으로 흡수되기 때문에 차량 내부에 있는 것이 안전하다. 전기연구원이 밝힌 낙뢰 예방법은 연구원 홈페이지를 참조하면 된다."]
    for i, input_text in tqdm(enumerate(input_texts)):
        term_width = 50
        input_tokens, label_tokens = tokenize_and_truncate(input_text, completion_length=args.max_new_tokens, prompt_length=None, tokenizer=tokenizer, device=device)

        re_decoded_input = tokenizer.batch_decode(input_tokens)[0]
        re_decoded_label = tokenizer.batch_decode(label_tokens)[0]

        print("input")
        print(re_decoded_input)
        print("label")
        print(re_decoded_label)

        # row["input"] = re_decoded_input
        # row["label"] = re_decoded_label

        # Generate and detect, report to stdout
        # print("#"*term_width)
        # print("Prompt:")
        # print(input_text)

        try:
            output_without_watermark, \
            output_with_watermark, \
            decoded_output_without_watermark, \
            decoded_output_with_watermark, _ = generate(input_tokens, 
                                                        args, 
                                                        model=model, 
                                                        device=device, 
                                                        tokenizer=tokenizer)
        except RuntimeError:
            print(input_tokens)

        without_watermark_detection_result, _, without_mask = detect(decoded_output_without_watermark, 
                                                    args, 
                                                    device=device, 
                                                    tokenizer=tokenizer)


                                                    
        with_watermark_detection_result, _, with_mask = detect(decoded_output_with_watermark, 
                                                args, 
                                                device=device, 
                                                tokenizer=tokenizer)
        
        print("without watermark")
        for t, m in zip(list(output_without_watermark[0]), without_mask):
            if m:
                print(tokenizer.decode(t), end="G")
            else:
                print(tokenizer.decode(t), end="R")


        print("with watermark")
        
        for t, m in zip(list(output_with_watermark[0]), with_mask):
            if m:
                print(tokenizer.decode(t), end="G")
            else:
                print(tokenizer.decode(t), end="R")


        print("#"*term_width)
        print("Output without watermark:")
        print(decoded_output_without_watermark)
        print("-"*term_width)
        print(f"Detection result @ {args.detection_z_threshold}:")
        pprint(without_watermark_detection_result)
        print(len(without_mask))
        print("-"*term_width)



        print("#"*term_width)
        print("Output with watermark:")
        print(decoded_output_with_watermark)
        print("-"*term_width)
        print(f"Detection result @ {args.detection_z_threshold}:")
        pprint(with_watermark_detection_result)
        print(len(with_mask))
        print("-"*term_width)

        # base = torch.cat((input_tokens, label_tokens), dim=1)
        # base_labels = base.clone()
        # base_labels[:,:base_labels.shape[1]-label_tokens.shape[1]+1] = -100

        without_watermark = torch.cat((input_tokens, output_without_watermark), dim=1)
        without_watermark_labels = without_watermark.clone()
        without_watermark_labels[:,:without_watermark_labels.shape[1]-output_without_watermark.shape[1]+1] = -100

        with_watermark = torch.cat((input_tokens, output_with_watermark), dim=1)
        with_watermark_labels = with_watermark.clone()
        with_watermark_labels[:,:with_watermark_labels.shape[1]-output_with_watermark.shape[1]+1] = -100

        # outputs = model(input_ids=base, labels=base_labels)
        # loss = outputs.loss # avg CE loss all positions (except -100, TODO plz check that this is working correctly)
        # ppl = torch.tensor(math.exp(loss))
        # print(loss.item(), ppl.item())

        outputs = model(input_ids=without_watermark, labels=without_watermark_labels)
        loss = outputs.loss # avg CE loss all positions (except -100, TODO plz check that this is working correctly)
        ppl = torch.tensor(math.exp(loss))
        print(loss.item(), ppl.item())

        outputs = model(input_ids=with_watermark, labels=with_watermark_labels)
        loss = outputs.loss # avg CE loss all positions (except -100, TODO plz check that this is working correctly)
        ppl = torch.tensor(math.exp(loss))
        print(loss.item(), ppl.item())


    # Launch the app to generate and detect interactively (implements the hf space demo)
    # if args.run_gradio:
        # run_gradio(args, model=model, tokenizer=tokenizer, device=device)

    return

if __name__ == "__main__":

    args = parse_args()
    try:
        main(args)
    finally:
        print("end")

