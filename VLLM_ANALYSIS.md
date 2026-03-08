# vLLM 코드 분석 가이드

## 1. 프로젝트 개요

vLLM은 **고성능 LLM 추론 엔진**으로, PagedAttention 기반의 메모리 관리와 continuous batching으로 높은 처리량을 달성합니다.

## 2. 디렉토리 구조

```
vllm/
├── entrypoints/         # 사용자 진입점 (LLM API, OpenAI 서버, CLI)
├── v1/                  # 현재 메인 엔진 (V1 아키텍처)
│   ├── engine/          # EngineCore, LLMEngine, AsyncLLM
│   ├── core/            # Scheduler, KV Cache Manager
│   ├── worker/          # GPU/CPU/TPU Worker
│   ├── executor/        # UniProc/Multiproc/Ray Executor
│   ├── attention/       # Attention 백엔드 (Flash, FlashInfer 등)
│   └── sample/          # Sampler, logits processor
├── engine/              # 레거시 엔진 (V1으로 리다이렉트)
├── config/              # VllmConfig 및 하위 설정들
├── model_executor/      # 모델 로딩 및 아키텍처 정의
├── multimodal/          # 이미지/오디오/비디오 처리
├── lora/                # LoRA 어댑터
├── distributed/         # 분산 처리 조율
├── inputs/              # 입력 전처리
├── compilation/         # CUDA graph, torch.compile
├── csrc/                # C++/CUDA 커널
└── kernels/             # Python 커널 래퍼
```

## 3. 핵심 아키텍처 흐름

```
┌──────────────────────────────────────────────────┐
│           사용자 인터페이스 레이어                    │
│   LLM() | AsyncLLM() | OpenAI HTTP API | CLI     │
└────────────────────┬─────────────────────────────┘
                     │
┌────────────────────▼─────────────────────────────┐
│            프론트엔드 (LLMEngine)                   │
│   InputProcessor → EngineCore → OutputProcessor   │
└────────────────────┬─────────────────────────────┘
                     │ (zmq 또는 in-memory)
┌────────────────────▼─────────────────────────────┐
│              EngineCore (내부 루프)                  │
│                                                    │
│  Scheduler ──→ Executor ──→ Worker                │
│     │              │           │                   │
│  요청 배칭      실행 백엔드    모델 forward pass    │
│  KV 블록 할당   (GPU/Ray)    Attention + Sampling  │
│                                                    │
│  KV Cache Manager (페이지 기반 블록 할당)            │
└──────────────────────────────────────────────────┘
```

## 4. 핵심 컴포넌트 상세

### 4.1 진입점 (Entry Points)
| 파일 | 역할 |
|------|------|
| `entrypoints/llm.py` | `LLM` 클래스 - 오프라인 추론용 Python API |
| `entrypoints/openai/api_server.py` | OpenAI 호환 HTTP 서버 |
| `entrypoints/cli/serve.py` | `vllm serve` CLI 명령 |

### 4.2 V1 엔진
| 파일 | 역할 |
|------|------|
| `v1/engine/core.py` | **EngineCore** - 시스템의 심장부. Scheduler + Executor 조율 |
| `v1/engine/llm_engine.py` | 동기 LLMEngine (generate 루프) |
| `v1/engine/async_llm.py` | 비동기 AsyncLLM (서버용) |
| `v1/engine/input_processor.py` | 사용자 입력 → EngineCoreRequest 변환 |
| `v1/engine/output_processor.py` | EngineCoreOutput → RequestOutput 변환 |
| `v1/engine/detokenizer.py` | 토큰 ID → 텍스트 변환 |

### 4.3 스케줄러
| 파일 | 역할 |
|------|------|
| `v1/core/sched/scheduler.py` | 요청 배칭, 우선순위, KV 블록 할당 결정 |
| `v1/core/sched/request_queue.py` | 요청 큐 관리 (FCFS, priority) |
| `v1/core/sched/output.py` | SchedulerOutput 데이터 구조 |

**스케줄러가 하는 일:**
1. 대기/실행/일시정지 요청 관리
2. KV 캐시 블록 할당
3. Prefill vs Decode 단계 관리 (chunked prefill)
4. `max_num_seqs`, `max_num_scheduled_tokens` 제약 적용

### 4.4 KV 캐시 (PagedAttention의 핵심)
| 파일 | 역할 |
|------|------|
| `v1/core/kv_cache_manager.py` | 블록 할당/해제 관리 |
| `v1/core/block_pool.py` | 물리 블록 풀 관리 |
| `v1/core/kv_cache_utils.py` | 블록 해싱 (prefix caching용) |

**핵심 개념:**
- KV 캐시를 고정 크기 **블록**(예: 16토큰)으로 분할
- 동일 프롬프트 프리픽스는 블록을 **공유** (prefix caching)
- OS의 가상 메모리 페이징과 유사한 원리

### 4.5 모델 실행
| 파일 | 역할 |
|------|------|
| `v1/executor/uniproc_executor.py` | 단일 GPU 실행 |
| `v1/executor/multiproc_executor.py` | 멀티 GPU (multiprocessing) |
| `v1/executor/ray_distributed_executor.py` | 분산 실행 (Ray) |
| `v1/worker/gpu_worker.py` | GPU 워커 (모델 로딩 + 실행) |
| `v1/worker/gpu/gpu_model_runner.py` | **실제 forward pass** (291KB, 가장 큰 파일) |

### 4.6 샘플링 파이프라인
```
모델 logits 출력
  → float32 변환
  → allowed token 필터링
  → bad words 제외
  → logit bias 적용
  → repetition/frequency/presence penalty
  → min_p 필터링
  → temperature 스케일링
  → top-k 필터링
  → top-p (nucleus) 필터링
  → 토큰 샘플링
  → logprobs 계산 (요청 시)
```

### 4.7 설정 시스템
```python
VllmConfig {
    model_config: ModelConfig          # 모델 이름, dtype, max_model_len
    scheduler_config: SchedulerConfig  # max_num_seqs, chunked_prefill
    cache_config: CacheConfig          # block_size, num_gpu_blocks
    parallel_config: ParallelConfig    # tensor/pipeline parallelism
    load_config: LoadConfig            # 모델 로딩 방식
    device_config: DeviceConfig        # GPU/CPU/TPU
    ...
}
```

## 5. 코드 읽기 추천 순서

1. **`vllm/entrypoints/llm.py`** - LLM 클래스로 전체 흐름 파악
2. **`vllm/v1/engine/core.py`** - EngineCore의 step() 메서드 (핵심 루프)
3. **`vllm/v1/core/sched/scheduler.py`** - 스케줄링 로직
4. **`vllm/v1/core/kv_cache_manager.py`** - KV 캐시 블록 관리
5. **`vllm/v1/worker/gpu/gpu_model_runner.py`** - 실제 모델 실행
6. **`vllm/v1/sample/sampler.py`** - 샘플링 로직
7. **`vllm/config/vllm.py`** - 통합 설정 구조

## 6. 핵심 설계 원칙

1. **PagedAttention** - OS 가상 메모리처럼 KV 캐시를 블록 단위로 관리
2. **Continuous Batching** - 요청이 끝나면 즉시 새 요청 투입 (정적 배치 X)
3. **Prefix Caching** - 동일 프리픽스의 KV 블록 재사용
4. **Pluggable Backend** - Attention, Executor, Worker 모두 교체 가능
5. **Frontend/Core 분리** - EngineCore는 별도 프로세스에서 실행 가능

## 7. 데스크탑에서 이어서 분석하기

아래 "데스크탑 연동 가이드" 섹션 참고.
