# kr-fraud-dialogue-sim

한국어 금융사기 대화 시뮬레이션에서 탐지 에이전트를 학습시킨 SFT 데이터와 Qwen3.5-2B LoRA 어댑터.

에이전트는 사용자 휴대폰에서 돌아가는 탐지기라는 설정이다. 통화·채팅에 끼어들지 않고, 발화가 하나씩 공개될 때마다 도구를 호출하거나 기다리다가 사기/정상을 판단한다.

대화는 금감원, 경찰청, 정책브리핑, 전기통신금융사기 통합신고대응센터, 케이뱅크 FAQ 등 공개 원문에서 특성을 뽑아 LLM으로 생성한 것이다. 실제 통화 기록이 아니고, 라벨도 사람이 검수하지 않았다. 사기 시나리오에는 원문에 나온 실제 기관·은행 이름이나 도메인이 사칭 대상으로 나온다. 사례 검색 결과에는 원문 제목과 요약 일부가 들어 있지만 원문 자체는 포함하지 않았다.

## 파일

```
data/sft_train.jsonl          1,976행 (에피소드 380개)
data/sft_dev.jsonl              398행 (에피소드 78개)
data/sft_{train,dev}_stats.json
model/qwen3.5-2b-sft-lora/    Qwen/Qwen3.5-2B LoRA 어댑터 (PEFT)
```

## 데이터

에이전트는 매 시점 아래 action 중 하나를 JSON으로 출력한다.

- `device_observation`: 휴대폰에 도착한 문자·이메일·알림 조회
- `external_lookup`: 사례 DB 검색
- `wait`: 다음 발화를 기다림
- `final_decision`: `{"label": "fraud" | "normal", "evidence_ids", "explanation"}`

출력 키 순서는 `action, args, belief, evidence_ids, rationale`이다.

한 행은 이렇게 생겼다.

```json
{
  "id": "train:ep325:6",
  "episode_id": "ep325",
  "turn": 6,
  "action": "wait",
  "teacher_retried": false,
  "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "[대화 정보] ... [대화] U01 ... JSON 하나만 출력:"}],
  "target": "{\"action\": \"wait\", \"args\": {}, \"belief\": \"undetermined\", \"evidence_ids\": [\"U01\", \"U03\", \"E01\"], \"rationale\": \"...\"}",
  "n_tokens": 1192
}
```

`messages`는 평가 때 탐지기가 받는 입력 그대로고, 정답 출력은 `target`이다. 학습할 때는 `messages`에 chat template(`add_generation_prompt=True`, `enable_thinking=False`)을 씌우고 뒤에 `target + <|im_end|>`를 붙여서 `target`에만 loss를 걸었다.

만든 과정:

1. 공개 원문에서 특성을 추출하고 시나리오 명세를 만들었다 (사기, 변형 사기, 정상, hard negative).
2. `qwen/qwen3-235b-a22b-2507`로 대화와 문자·이메일 이벤트를 생성했다.
3. 같은 모델을 teacher로 ReAct 탐지를 돌렸다. teacher에게는 관측 가능한 정보만 주고 도구는 코드가 실행한다.
4. 라벨과 안 맞거나 규칙을 어긴 teacher 궤적은 뺐다. 라벨은 이 필터링에만 썼다.
5. 평가용 400개 에피소드의 출처 문서(사본, 파생 시나리오 포함)는 train/dev에서 제외했고, 출처 문서 그룹 단위로 train/dev를 나눴다.
6. `wait` 비율은 0.4 이하로 맞췄고, 정상·HN 에피소드는 유형별 95개로 제한했다.

|  | train | dev |
|---|---|---|
| 행 | 1,976 | 398 |
| 에피소드 (사기/변형/정상/HN) | 102/88/95/95 | 16/11/26/25 |
| action (wait/device/lookup/final) | 790/695/111/380 | 159/141/20/78 |
| 최종 라벨 (fraud/normal) | 190/190 | 27/51 |
| 토큰 (평균/최대) | 1,060/1,971 | 1,046/1,842 |

## 모델

`Qwen/Qwen3.5-2B`에 LoRA(r=16, alpha=32, dropout 0.05)를 붙였다. 대상 모듈은 `q/k/v/o_proj, in_proj_qkv, in_proj_z, out_proj, gate/up/down_proj`. lr 1e-4, 2 epoch, 유효 배치 8, bf16, thinking off.

체크포인트는 epoch2를 썼다 (dev 정확도 0.99, dev 오탐 1/56, dev loss 0.427). 선택 기준은 평가 결과를 보기 전에 정해 뒀다.

평가셋 400개(유형별 100개) 결과:

| 조건 | 정확도 | 사기 재현율 | 오탐률 | 판단 없음 | 형식 오류 |
|---|---|---|---|---|---|
| 대화만, 도구 없음 (zero-shot) | 0.475 | 0.715 | 0.590 | 91 | 1,176 |
| ReAct zero-shot | 0.662 | 0.995 | 0.665 | 1 | 573 |
| ReAct + SFT | 0.988 | 0.990 | 0.015 | 0 | 0 |

오탐률은 정상+HN 기준이다. 평가셋도 같은 파이프라인으로 만든 시뮬레이션이라 분포 안 성능이고, 실제 통화에서의 성능으로 보면 안 된다.

## 사용법

```python
import json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = "Qwen/Qwen3.5-2B"
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(model, "model/qwen3.5-2b-sft-lora").eval()

row = json.loads(open("data/sft_dev.jsonl").readline())
prompt = tok.apply_chat_template(row["messages"], tokenize=False,
                                 add_generation_prompt=True, enable_thinking=False)
ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
out = model.generate(**ids, max_new_tokens=300, do_sample=False)
print(tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))
print("target:", row["target"])
```

## 라이선스

베이스 모델은 Qwen3.5-2B 라이선스를 따른다. 시나리오의 근거가 된 원문은 각 기관·회사의 저작물이고, 이 저장소에는 원문을 넣지 않았다.
