# 벤토 불새 24

2024년형 오픈휠 레이싱카를 직접 만든 본모습이다. 사진 주소는 차량 폴더의 `about.json`에 있다. 포뮬러 1 공개 사진에서 앞뒤 바퀴 중심을 3.60 m 간격으로 두고 위에서 본 폭과 옆에서 본 높이를 맞췄다. 제조사가 제공한 도면은 없어서 변속기 덮개, 바닥, 디퓨저, 조종석 내부와 보이지 않는 면을 추정했다. 로고와 광고를 쓰지 않았다. 24는 이 차에 부여한 가상 경기 번호다.

## 재현

저장소 루트에서 실행한다. Python 3, NumPy, SciPy가 필요하다. 게임 도구는 Node.js와 npm ci로 준비한다.

```sh
python3 cars/vento/bulsae/make/make.py
node domains/vehicles/_module/pipeline/shade.mjs cars/vento/bulsae/bulsae.glb
npm run check -- cars/vento/bulsae
npm start
```

시험장에서 `/cars/drive?car=vento-bulsae`를 연다. W로 가속하고 A와 D로 조향한다. S는 제동과 후진, C는 시점 전환, R은 출발 위치로 돌아가기다. DRS 스위치로 뒷날개를 움직인다. `/cars/look?car=vento-bulsae`에서 외관도 볼 수 있다. 주변광 계산은 GLB를 만든 다음에 한 번만 한다.

## 형상과 부품

- 제작 좌표는 앞차축이 원점이다. x는 뒤, y는 위, z는 운전자 왼쪽이다. m 단위다. 저장할 때 게임 좌표로 옮긴다.
- `body.py`의 단면과 개구부를 조정하면 노즈, 조종석, 사이드포드, 흡기, 엔진 덮개, 바닥 형상이 바뀐다. 측면 띠와 카본 경계는 삼각형을 직접 나눈다.
- `aero.py`가 앞날개의 네 익면, 뒤 익면, 지지대와 플랩을 만든다. 플랩은 최대 0.422 rad 열리며 액추에이터 본체는 고정이다. 후미등 세 곳은 게임 미등과 제동 입력을 따른다.
- `rolling.py`의 앞뒤 슬릭 폭은 305 mm와 405 mm다. 서스펜션은 고정이고 네 바퀴와 운전대가 각각 움직인다. 앞바퀴 회전각 한도는 22도다.
- `make.py`는 주행 수치와 조작을 설정하고 공통 도구로 GLB를 만든다. 최고 출력, 회전수와 변속기, 항력과 다운포스는 게임용 근사값이다. 하이브리드 구동은 합산 출력으로 나타냈다.
- 별도 폴더에 전시용 고해상도 모델을 만들려면 `python3 cars/vento/bulsae/make/make.py /tmp/vento-detail`을 실행한다. 전시용은 한 단계만 있고 게임 파일은 네 단계다.
- Blender에서 `parts.glb`를 열어 이름을 유지한 채 수정할 수 있다. 오른쪽 바퀴는 참고용이므로 왼쪽만 수정한다. 압축 없이 같은 파일로 내보내고 `make.py --edit`를 쓴다. 삼각형 구성을 바꾸면 별도 bpy 모듈이 필요하다. 이름과 재질을 유지한다. 원본 parts.glb를 다른 곳으로 옮긴 뒤 `make.py --parts`를 실행하면 편집 전 상태를 다시 만든다. 기본 빌드는 파이썬 코드만 읽는다.

## 소리

14개 Ogg 파일이 포함되어 있다. 1.6 L 90도 V6 터보의 가속과 감속을 engine-sim으로 합성했다. 녹음한 음원은 없다. 기본 시동 모터가 13,500 rpm용 엔진을 시동시키지 못해, 합성할 때만 시동 모터를 4,500 rpm으로 바꿨다. 게임 공통 코드는 그대로 사용한다.

엔진 제원을 바꾼 경우 먼저 `make.py`를 실행한 뒤 ffmpeg을 준비하고 `node cars/vento/bulsae/make/engine.mjs`로 소리를 만든다. 이 명령은 각 파일을 48 kHz로 디코딩하고 저장소의 측정 함수로 크기와 반복 경계를 확인한다. `make.py`를 다시 실행하면 같은 제원일 때 측정값과 소리 설정을 유지한다. 마지막에 음영과 차량 검사를 실행한다.

YunhoKim21 · CC BY 4.0 · https://creativecommons.org/licenses/by/4.0/
