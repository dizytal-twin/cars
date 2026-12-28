1. **열기**: Blender에서 File > Import > glTF 2.0으로 `cars/odysseus/r5/make/parts.glb`를 연다. 부품이 이름대로 따로 들어 있다.
2. **바꾸기**: 부품을 고친 뒤 File > Export > glTF 2.0(형식 glTF Binary `.glb`, Compression은 끄고)로 **같은 파일에** 덮어쓴다. 부품의 이름은 그대로 둔다.
3. **돌리기**: 저장소 맨 위 폴더에서 `uv run --no-project --python 3.13 --with bpy==5.3.1 --with scipy --with shapely python cars/odysseus/r5/make/make.py` 한 줄이면 모든 단계가 새로 나온다(4~6분, 붐비는 컴퓨터에서는 15분. 모양만 빨리 보려면 끝에 `shade=0`을 붙인다: 1분쯤이고 구석의 그늘이 빠진다). 이어서 `npm run check -- cars/odysseus/r5`, `npm run look -- cars/odysseus/r5`.

# 오디세우스 R5(처음 이름은 나래)를 손으로 고치기

돌리면 무엇이 바뀐 것으로 읽혔는지 말해 준다. 바꾼 것이 없으면 "손으로 바꾼 것이 없다"이고 차는 그대로다. 먼저 보기만 하려면 끝에 폴더를 붙인다: `… make.py .cache/out`.

## 부품

왼쪽과 오른쪽에 같이 있는 것은 **왼쪽 반만** 들어 있고 돌릴 때 오른쪽이 거울처럼 만들어진다. `other_side_only_to_look_at`은 오른쪽을 보여 주기만 하는 것이라 고쳐도 읽지 않는다.

| 어디 | 이름 |
|---|---|
| 겉판 | `hood` `fender` `roof` `trunk` `body` `door` `fuel_flap` `fin` |
| 앞 | `bumper_front` `grille`(테두리) `honeycomb`(벌집) `front_blade`(범퍼 아래의 은색과 검은 날) `gill`(범퍼 끝의 세로 구멍) `headlamp` `badge_front` `plate_front` |
| 뒤 | `bumper_rear` `diffuser` `exhaust` `boot_lip` `taillamp` `taillamp_lid`(트렁크에 달린 쪽) `stop_lamp` `badge_rear` `plate_rear` |
| 창과 거울 | `windscreen` `rear_window` `window_door` `window_rear` `mirror` `wiper` `cowl` |
| 손잡이, 바퀴 | `handle` `wheel_front` `wheel_rear` |
| 속 | `cabin` `cabin_middle` `steering` `frames` `boot` `wheel_wells` `underside` `underside_middle` |

엠블럼 자리(`badge_front`, `badge_rear`)와 번호판은 비워 두었다. 상표와 글자는 넣지 않는다.

## 무엇이 되나

- **밀고 당기기**: 점을 옮기기만 하면(비례 편집, 조각) 먼 단계도 같은 만큼 따라 움직인다. 가장 안전하다.
- **새로 짓기**: 면을 나누거나 부품을 통째로 바꿔도 된다. 먼 단계는 그 단계의 삼각형 수에 맞춰 저절로 줄인다.
- **빼기**: 물건을 지우면 모든 단계에서 없어진다.
- **더하기**: 새 물건을 만든다. 이름이 있는 부품의 이름과 `_`로 시작하면 그것에 붙어 함께 열린다: `trunk_spoiler`는 트렁크와, `hood_scoop`은 보닛과. 이름이 `_half`로 끝나면 왼쪽에 만든 것이 오른쪽에도 생긴다: `hood_scoop_half`.
- **재질**: 이름이 뜻이다. `paint`는 게임이 차의 색을 칠하는 곳, `glass`는 유리, `satin`은 무광 은색(앞의 날, 그릴 테두리, 창 둘레, 거울), `gloss`는 유광 검정, `trim`은 검은 플라스틱, `cutface`는 휠의 밝은 앞면. 색만 다른 새 재질을 만들어 입혀도 되고, 그 색 그대로 나온다.
- **등**: 재질이 `light_…`인 면이 켜진다. `light_line_L` 앞등 위의 선(주간등. 그쪽 지시등이 깜박이는 동안은 꺼진다), `light_drl` 바깥 끝과 두 렌즈 사이의 방울(주간등), `light_low` 하향등(바깥 렌즈), `light_inner`와 `light_high` 상향등에 켜지는 안쪽 렌즈와 등, `light_front_L` 앞 지시등, `light_tail` 미등(제동 때 더 밝다), `light_brake` 제동 때만 켜지는 그 아래의 가는 선, `light_stop` 뒷유리 위의 제동등, `light_reverse` 후진등, `light_rear_L` 뒤 지시등. 등을 옮기면 빛이 퍼지는 자리도 새 등에서 다시 잰다.

옮기면 안 되는 것: 문과 덮개가 도는 축, 바퀴의 자리, 좌석은 이 파일이 아니라 `make.py`(`moving`)와 `shape.py`(`WHEELBASE`, `HUB`)의 숫자다. 문틈에 닿는 가장자리를 옮기면 옆의 부품도 함께 옮긴다.

## 숫자로 고치기

| 파일 | 무엇 |
|---|---|
| `skin-body.glb`, `skin-ring.glb`, `shape.py` | 겉면(왼쪽 반의 점 두 판), 축거, 바퀴의 자리와 크기 |
| `panels.py` | 겉면에서 오리는 윤곽(문, 창, 등, 그릴)과 주름, 입술, 바퀴 둘레 |
| `parts.py`, `donor.glb` | 등의 속, 벌집, 휠, 배기구, 실내. 거울과 손잡이와 날은 `donor.glb`의 것이다 |
| `make.py` | 재질, 등이 켜지는 법, 문의 축, 무게, 운전 값 |
| `cut.py`, `alter.py` | 오리는 도구, `parts.glb`를 쓰고 읽는 도구. 이 차만의 것이 아니다 |
| `from_source.py` | `skin-*.glb`와 `donor.glb`를 바탕 모델(`about.json`의 "모델")에서 뜬 것. 다시 돌릴 일은 없다 |

스크립트를 고친 뒤에는 `make.py fresh`로 돌린다. `parts.glb`를 스크립트대로 새로 쓰므로 **손으로 고친 것은 사라진다**. 손으로 고친 뒤에는 `fresh`를 붙이지 않는다.

## 어림한 값

- 앞바퀴에 실리는 무게의 몫 0.56: 제원표에 없어 같은 짜임(앞에 세로로 놓은 V6, 네 바퀴 굴림)의 차에서 어림했다.
- 뒤 지시등: 본 영상은 미국 판이라 그 자리가 붉은 제동등이었다. 유럽 판은 아래의 골이 진 자리가 주황으로 깜박인다고 보고 그렇게 했다.
- 등의 밝기(칸델라)는 법이 정한 범위 안에서 고른 값이다.
- 엔진 소리의 3,300 rpm 위는 녹음에 없어 가장 높은 데를 끌어올렸다(`sounds.py`).

## 소리

`sounds/`의 열세 개는 `sounds.py`가 CC0 녹음 넷에서 만들었다(출처는 `about.json`). 파일을 바꾸면 `npm run sounds -- cars/odysseus/r5`로 크기를 다시 잰다.
