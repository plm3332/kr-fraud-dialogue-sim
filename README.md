# kr-fraud-dialogue-sim

한국어 금융사기(보이스피싱·스미싱·대출빙자·투자유도 등) **시뮬레이션 대화**에서, 휴대폰 위 탐지 에이전트가 대화를 한 발화씩 지켜보며 도구를 호출하고 사기/정상을 판단하도록 학습시킨 **ReAct SFT 데이터셋**과 **Qwen3.5-2B LoRA 어댑터**입니다.

> **먼저 읽어 주세요**
> - 대화는 공공기관·금융회사가 공개한 원문(금감원, 경찰청, 정책브리핑, 전기통신금융사기 통합신고대응센터, 케이뱅크 FAQ 등)에서 추출한 특성을 바탕으로 LLM이 생성한 **시뮬레이션**입니다. 실제 통화 기록이 아닙니다.
> - 라벨과 teacher 판단은 자동 생성·자동 필터링된 것이며 사람이 검증하지 않았습니다.
> - 사기 시나리오에는 원문에 나온 실제 기관·금융회사 이름과 도메인이 **사칭 대상으로** 등장합니다.
> - 사례 검색(`external_lookup`) 결과에는 공개 원문의 제목과 추출 요약이 일부 포함됩니다. 원문 자체는 포함하지 않습니다.
> - 연구 목적의 파일럿 결과물입니다. 실서비스 탐지에 그대로 쓰지 마세요.

## 구성

```
data/
  sft_train.jsonl        학습 1,976행 (에피소드 380개)
  sft_dev.jsonl          검증   398행 (에피소드  78개)
  sft_train_stats.json   행동·라벨·토큰 분포
  sft_dev_stats.json
model/
  qwen3.5-2b-sft-lora/   Qwen/Qwen3.5-2B용 LoRA 어댑터 (PEFT)
```

## 데이터셋

### 작업 설정
탐지 에이전트는 통화·채팅 참여자가 아니며, 매 시점마다 다음 중 하나를 JSON으로 출력합니다.

| action | 설명 |
|---|---|
| `device_observation` | 지금까지 휴대폰에 도착한 문자·이메일·알림 조회 |
| `external_lookup` | 사례 DB 검색 (공개 원문 기반 사례 카드) |
| `wait` | 다음 발화 관찰 |
| `final_decision` | 최종 판단 `{"label": "fraud" \| "normal", "evidence_ids", "explanation"}` |

출력 형식: `{"action", "args", "belief", "evidence_ids", "rationale"}`

### 행 형식
```json
{
  "id": "train:ep325:6",
  "episode_id": "ep325",
  "turn": 6,
  "action": "wait",
  "teacher_retried": false,
  "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "[대화 정보] ... [대화] U01 ... [내 도구 호출 기록] T01 ... JSON 하나만 출력:"}],
  "target": "{\"action\": \"wait\", \"args\": {}, \"belief\": \"undetermined\", \"evidence_ids\": [\"U01\", \"U03\", \"E01\"], \"rationale\": \"...\"}",
  "n_tokens": 1192
}
```
- `messages`는 평가 시 탐지기가 받는 입력과 똑같습니다(system + user). 정답 assistant 출력은 `target`에 따로 있습니다.
- 학습 시에는 `messages`에 chat template(`add_generation_prompt=True`, `enable_thinking=False`)을 적용한 뒤 `target + <|im_end|>`를 붙이고, `target` 부분에만 loss를 줍니다.

### 만든 방법
1. 공개 원문에서 사기·정상 특성 추출 → 시나리오 명세 설계(사기 / 변형 사기 / 정상 / Hard Negative)
2. `qwen/qwen3-235b-a22b-2507`로 대화·문자·이메일 이벤트 생성
3. 같은 모델을 teacher로 ReAct 탐지 실행(관측 정보만 제공, 도구는 코드가 실행)
4. 정답 라벨과 맞지 않거나 규칙을 어긴 teacher 궤적은 제외(라벨은 이 필터에서만 사용)
5. 평가용 400개 에피소드의 출처 문서와 그 사본·파생 시나리오는 train/dev에서 제외하고, 출처 문서 그룹 단위로 train/dev 분할
6. `wait` 비율 상한 0.4로 서브샘플링, 정상·HN 에피소드는 유형별 95개로 상한

### 통계

| | train | dev |
|---|---|---|
| 행 | 1,976 | 398 |
| 에피소드 (사기 / 변형 사기 / 정상 / HN) | 102 / 88 / 95 / 95 | 16 / 11 / 26 / 25 |
| 행동 (wait / device_observation / external_lookup / final_decision) | 790 / 695 / 111 / 380 | 159 / 141 / 20 / 78 |
| 최종 라벨 (fraud / normal) | 190 / 190 | 27 / 51 |
| 토큰 (평균 / 최대) | 1,060 / 1,971 | 1,046 / 1,842 |

## 모델: `model/qwen3.5-2b-sft-lora`

- 베이스: [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B)
- LoRA r=16, α=32, dropout 0.05, 대상 모듈 `q/k/v/o_proj, in_proj_qkv, in_proj_z, out_proj, gate/up/down_proj`
- lr 1e-4(warmup 후 선형 감소), 2 epoch, 유효 배치 8, bf16, thinking off, 최대 길이 6,144
- 체크포인트: epoch2 (dev ReAct 정확도 0.99, dev 오탐 1/56, dev loss 0.427). 평가 결과를 보기 전에 정한 규칙으로 선택했습니다.

### 평가 (별도 평가셋 400 에피소드, 유형별 100개)

| 조건 | 정확도 | 사기 재현율 | 오탐률 (정상+HN) | 판단 없음 | 형식 오류 |
|---|---|---|---|---|---|
| 2B 대화만 (도구 없음, zero-shot) | 0.475 | 0.715 | 0.590 | 91 | 1,176 |
| 2B ReAct zero-shot | 0.662 | 0.995 | 0.665 | 1 | 573 |
| **2B ReAct + SFT (이 어댑터)** | **0.988** | **0.990** | **0.015** | **0** | **0** |

평가셋도 같은 파이프라인으로 생성한 시뮬레이션이며 라벨은 미검증입니다. 이 수치는 같은 분포 안에서의 결과이며, 실제 통화에서의 탐지 성능을 뜻하지 않습니다.

### 사용 예시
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

## 라이선스·출처
- 베이스 모델 라이선스는 Qwen3.5-2B의 라이선스를 따릅니다.
- 시나리오의 근거가 된 원문은 각 기관·회사의 저작물이며, 이 저장소는 원문을 재배포하지 않습니다.
