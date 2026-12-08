"""Original multilingual long-context tasks. Each split uses a different document format."""

# The first 12 items are training subjects, the next 4 validation and the last 4 test.
TOPIC = {
    "zh": "木刻体验 城市速写 摄影漫步 粘土制作 旧书装帧 亲子绘本 手绘地图 纸艺灯笼 织物拼贴 园林导览 水彩研习 竹编入门 观星夜谈 望远镜入门 云图阅读 月相观察 室内乐专场 爵士沙龙 古典吉他午场 民谣合唱会",
    "ja": "木版画 街角スケッチ 写真散歩 粘土細工 古書の製本 親子の絵本 手描き地図 紙のランタン 布のコラージュ 庭園案内 水彩画 竹細工 星空観察 望遠鏡入門 雲の読み方 月の満ち欠け 室内楽演奏会 ジャズサロン ギター昼公演 民謡合唱会",
    "ko": "목판화 도시스케치 사진산책 점토공예 고서제본 가족그림책 손그림지도 종이등 천콜라주 정원해설 수채화 대나무공예 별자리관찰 망원경입문 구름지도 달의위상 실내악공연 재즈살롱 기타낮공연 민요합창",
    "en": "woodcuts|urban sketching|photo walks|clay modeling|bookbinding|family picture books|map drawing|paper lanterns|textile collage|garden tours|watercolors|basket weaving|stargazing|introductory telescopes|cloud charts|lunar phases|chamber music|jazz salon|guitar matinee|folk choir",
}
VENUE = {
    "zh": "柳桥 榆林 南溪 绿坪 蓝湾 石岸 莲池 春江 松园 白沙 东坡 丹湖 初阳 星野 岛北 岩峰 灯塔 长河 红砖 青门",
    "ja": "柳橋 楡林 南川 緑ヶ丘 青浜 石岸 蓮池 春江 松園 白砂 東坂 丹沢 朝日 星野 島北 岩峰 灯台 長川 赤煉瓦 青門",
    "ko": "버들교 느릅숲 남천 푸른뜰 푸른만 돌강변 연못 봄강 솔원 흰모래 동산 단호 새빛 별들 북섬 바위봉 등대 장강 붉은벽돌 푸른문",
    "en": "Willow Bridge|Elm Grove|South Creek|Green Lawn|Blue Bay|Stone Bank|Lily Pond|Spring River|Pine Park|White Sand|East Hill|Red Lake|Dawn Point|Star Meadow|North Isle|High Ridge|Lighthouse|Long River|Brick Court|Blue Gate",
}
# Two non-numeric fields matter to the final request.
NOTE = {
    "zh": "有人希望提前看到材料清单|第一次参加的人需要更清楚的方向标识|小组轮换时出现了短暂等待|大家很喜欢结束前的展示|工作人员建议把桌子分成两排|有人希望在周末加开一场|参与者主动分享了各自的做法|提前开放签到后入口不再拥挤|需要多留一点提问时间|阳光太强，下午的座位应当调整|大字版说明书很受欢迎|第一次示范时后排看不清|分组讨论让新来的成员更放松|备用座椅最后全部用上了|休息区的安静座位需求较多|临近结束时仍有人来领取资料|有人询问下次集合地点|下午的引导标记比上午更清楚|合照耽误了散场|希望下次提供纸质节目单",
    "ja": "材料一覧を前もって見たいとの声があった|初参加の人に向けた道案内が必要だった|グループ交代の際に少し待ち時間があった|最後の発表が好評だった|机を二列にする案が出た|週末の追加開催を望む声があった|参加者が自然に手順を教え合った|受付を早めたところ入口の混雑が減った|質問の時間をもう少し確保したい|午後は日差しが強く座席の工夫が必要だった|大きな文字の手引きが喜ばれた|最初の実演が後方から見えにくかった|少人数の話し合いで初参加者の緊張がほぐれた|予備の椅子をすべて使った|静かに休める席が人気だった|終了直前にも資料を受け取る人がいた|次回の集合場所について質問があった|午後の案内表示は午前より見やすかった|記念撮影で退場が遅れた|次回は紙のプログラムも欲しいとの声があった",
    "ko": "미리 준비물 목록을 보고 싶다는 의견이 있었다|처음 온 사람을 위한 길 안내가 부족했다|조를 바꿀 때 잠시 기다려야 했다|마지막 발표가 좋은 반응을 얻었다|책상을 두 줄로 놓자는 제안이 나왔다|주말에 한 번 더 열어 달라는 요청이 있었다|참가자들이 각자의 방법을 서로 알려 주었다|접수를 일찍 시작하니 입구 혼잡이 줄었다|질문 시간을 더 늘릴 필요가 있었다|오후 햇빛이 강해 좌석 배치를 바꿔야 했다|큰 글씨 안내문이 인기를 얻었다|첫 시범이 뒷자리에서 잘 보이지 않았다|소그룹 토론으로 처음 온 사람이 긴장을 풀었다|여분의 의자를 전부 사용했다|조용하게 쉴 수 있는 자리가 인기였다|마감 직전에도 자료를 받는 사람이 있었다|다음 집합 장소에 대한 질문이 나왔다|오후 안내 표지가 더 잘 보였다|단체 사진을 찍느라 퇴장이 늦어졌다|다음에는 종이 프로그램을 달라는 의견이 있었다",
    "en": "Visitors asked for an advance supply list|First-time visitors needed clearer directions|Teams waited briefly between rotations|The closing showcase was a favorite|The facilitator suggested two rows of tables|Visitors requested another session on the weekend|Several participants shared tips unprompted|Early check-in reduced crowding at the door|Questions needed a longer slot|Afternoon glare made some seats uncomfortable|The large-print guide was especially popular|People in back could not see the first demonstration|Small groups helped newcomers relax|Every spare chair was eventually needed|The quiet seats in the lobby filled quickly|People still requested handouts near closing time|Someone asked about the next meeting point|The afternoon signs were easier to read|The group photo slowed the exit|People asked for paper programs next time",
}
FORM = {
    "zh": [
        "〔{uid}〕{loc}·{topic}，第{day}日 {h}:00 开始，时长{minutes}分钟。计划{p}人，实到{a}人。现场记录为“{note}”。",
        "{uid}  课程档案｜{topic}（{loc}）\n日期为第{day}天，{h}时起共{minutes}分钟。原定人数{p}，签到人数{a}。反馈：{note}。",
        "{uid} | {day}日 {h}:00 | {loc} | {topic} | {minutes} 分钟 | 预计 {p} | 到场 {a} | {note}",
        "天文小组 {uid} 的日志：在{loc}安排了“{topic}”。第{day}天的观测从{h}点展开，持续{minutes}分钟。{p}个预约中有{a}人到场。带队员写道：“{note}。”",
        "演出场记 #{uid}\n场馆 {loc} / 节目 {topic} / 第{day}晚 {h}点 / 演出{minutes}分钟\n可售{p}席，入座{a}席。观众留言：{note}。",
    ],
    "ja": [
        "〔{uid}〕{loc}・{topic}。{day}日目の{h}時から{minutes}分。予定{p}名、出席{a}名。担当者の記録「{note}」。",
        "{uid} 講座記録｜{topic}（{loc}）\n第{day}日、{h}時開始、所要{minutes}分。予定人数は{p}名で、実際の参加は{a}名。感想：{note}。",
        "{uid} | {day}日目 {h}:00 | {loc} | {topic} | {minutes}分 | 計画{p}名 | 参加{a}名 | {note}",
        "観察班 {uid} の日誌。{loc}で「{topic}」を実施した。{day}日目の{h}時に始まり、{minutes}分続いた。予約{p}名のうち{a}名が参加。引率者によると、{note}。",
        "公演メモ #{uid}\n会場 {loc} / 演目 {topic} / 第{day}夜 {h}時 / 上演時間{minutes}分\n販売可能席は{p}席、入場は{a}名。観客の声：{note}。",
    ],
    "ko": [
        "〔{uid}〕{loc}의 {topic} 수업은 {day}일 차 {h}시부터 {minutes}분 동안 열렸다. 계획 {p}명, 실제 참석 {a}명. 현장 기록에 따르면 {note}.",
        "{uid} 수업 일지｜{topic} ({loc})\n{day}일 차에 {h}시부터 {minutes}분간 진행했다. 예정 인원은 {p}명이고 참석 인원은 {a}명이다. 의견: {note}.",
        "{uid} | {day}일 차 {h}:00 | {loc} | {topic} | {minutes}분 | 예정 {p}명 | 참석 {a}명 | {note}",
        "천문 모임 {uid}의 일지. {loc}에서 {topic} 활동을 진행했다. {day}일 차 {h}시에 시작해 {minutes}분 뒤 마쳤다. 예약자 {p}명 중 {a}명이 왔다. 인솔자 기록에 따르면 {note}.",
        "공연 기록 #{uid}\n공연장 {loc} / 프로그램 {topic} / {day}일 차 저녁 {h}시 / 공연 시간 {minutes}분\n판매 가능 좌석 {p}석 중 {a}석이 찼다. 관객 의견: {note}.",
    ],
    "en": [
        "[{uid}] {loc}, {topic} on day {day} at {h}:00 for {minutes} minutes. Expected {p} people, attended {a}. Field report: {note}.",
        "{uid} Class file | {topic} ({loc})\nDay {day}, {h}:00, duration {minutes} minutes. We planned for {p} participants and checked in {a}. Comment: {note}.",
        "{uid} | day {day} at {h}:00 | {loc} | {topic} | {minutes} min | planned {p} | attended {a} | {note}",
        "Astronomy group {uid} took the {topic} session to {loc}. Its log lists day {day} at {h}:00 and a duration of {minutes} minutes. Of {p} bookings, {a} arrived. The group leader wrote, “{note}.”",
        "Performance notes #{uid}\nVenue {loc} / Program {topic} / Evening {day} at {h}:00 / Duration {minutes} minutes\nOccupied {a} of {p} tickets available. Audience feedback: {note}.",
    ],
}
SCENES = (
    "retrieval",
    "analysis",
    "writing",
    "structured",
    "planning",
    "reasoning",
    "analysis",
    "structured",
    "writing",
    "reasoning",
)
TASK = {
    "zh": [
        "请查出 {keys} 的场地、具体时段和反馈原文，按编号在问题中的顺序逐条回答。再指出哪两场的开始时间最接近。并列时保留全部组合。",
        "请比较 {keys} 的到场率。给出每场的分数和百分比，按到场率从高到低排列，最后计算这些场次合并后的到场率。",
        "我要给下一班志愿者留一张交接便条。以 {keys} 的现场反馈为依据，先交代每场的主题和地点，再提出两条可以马上尝试的改进。请标明建议对应的编号。",
        "从以上资料抽取 {keys}。用 JSON 数组列出每场编号、地点、主题、日期、开始时间、时长和到场人数，另加一个字段记录原计划与实际人数之差。只依据原文。",
        "明天要重开 {keys}，从上午九点依照给定编号依次安排，每场沿用原有时长，中间各留十五分钟。请写出新时间表，并为每场列出一项针对原反馈的准备工作。",
        "限定 {keys} 这几场，按实到人数乘以活动分钟数计算各场参与人分钟，再算总人小时。说明哪场贡献最多，列出读到的数值和算式。",
        "观星社正为下一轮做准备。只读 {keys} 这几组记录，复核各组没有到场的预约人数，并把带队意见中有关安排的部分写成清单。保留组号。",
        "把 {keys} 的观测日志改写为一份按实际开始先后排列的中文简报。每个条目都要写明天数、场地、观测内容、参加人数与结束时刻。",
        "根据演出场记 {keys} 给艺术总监写一封简短的复盘邮件。逐场引用留言，写明演出场馆，并给出下一轮排期时值得保留和调整的做法。",
        "请计算 {keys} 各场的空座数及空座率，把所有场次的空座数相加，最后解释按空座数和按空座率排序有何区别。答案里保留场次编号。",
    ],
    "ja": [
        "記録 {keys} から会場、開始時刻と所要時間、感想の原文を指定順に取り出してください。開始時刻の差が最も小さい組も挙げ、同点ならすべて示してください。",
        "{keys} の参加率を分数と百分率で示し、高い順に並べてください。最後に全対象をまとめた参加率を計算し、分母も明記してください。",
        "次の担当者への引き継ぎ文を日本語で作ってください。{keys} のテーマと会場を記し、各感想に基づいてすぐ試せる改善案を二つ、根拠の番号とともに示してください。",
        "{keys} の記録だけを JSON 配列にしてください。項目は番号、会場、テーマ、日、開始時刻、所要時間、参加者数、予定と実際の人数差です。キーは日本語にしてください。",
        "{keys} を明日九時から指定順にもう一度開きます。元の所要時間を保ち、合間に十五分ずつ休憩を入れた進行表を作り、各感想から準備すべき点を一つずつ挙げてください。",
        "{keys} だけについて、参加者数と実施時間を掛けた延べ参加時間を分単位で求め、合計を時間単位に直してください。最大の回と計算過程を示してください。",
        "次回の観察会のために、班 {keys} の欠席者数を予約数から求め、引率者の感想を準備用の短いチェックリストに直してください。班番号を明記してください。",
        "観察班 {keys} の日誌を開始日時順に並べた日本語の報告書にまとめ、日、会場、内容、参加人数、終了時刻を各項目に入れてください。",
        "公演記録 {keys} に基づく短いメールを芸術監督に送るつもりです。各会場と観客の声を引用し、次回残す工夫と変える点を提案した文案を書いてください。",
        "公演 {keys} ごとの空席数と空席率を計算し、空席数の合計を求めてください。席数と割合で順位が変わる可能性も説明し、公演番号を残してください。",
    ],
    "ko": [
        "기록 {keys}의 장소, 시작 시각과 소요 시간, 현장 의견 원문을 요청한 순서대로 적어 주세요. 시작 시각 차이가 가장 작은 두 행사도 찾고 동률이면 모두 표시하세요.",
        "{keys}의 참석률을 분수와 백분율로 계산해 높은 순서대로 정리해 주세요. 마지막으로 모든 해당 행사를 합친 참석률과 분모를 알려 주세요.",
        "다음 담당자에게 줄 인수인계 메모를 한국어로 써 주세요. {keys}의 주제와 장소를 적고, 현장 의견을 근거로 바로 시도할 개선안 두 가지를 해당 번호와 함께 제안해 주세요.",
        "{keys}의 정보만 JSON 배열로 정리해 주세요. 각 항목에는 번호, 장소, 주제, 날짜, 시작 시각, 소요 시간, 참석 인원, 예정 인원과 실제 인원의 차이를 한국어 키로 넣어 주세요.",
        "내일 오전 아홉 시부터 {keys} 행사를 주어진 순서로 다시 엽니다. 원래 소요 시간을 유지하고 사이에 15분씩 쉬는 시간표를 만들고, 의견을 반영한 준비 사항을 행사별로 한 가지씩 적어 주세요.",
        "{keys}에 한해 실제 참석 인원에 소요 시간을 곱해 각 행사의 총 참여 시간을 인분으로 계산하고 합계를 인시로 바꿔 주세요. 가장 큰 값을 낸 행사와 계산 과정도 적어 주세요.",
        "다음 관찰 모임을 위해 {keys}의 예약자 가운데 참석하지 않은 인원을 구하고 인솔자의 의견을 짧은 준비 목록으로 바꿔 주세요. 모임 번호를 남겨 주세요.",
        "관찰 모임 {keys}의 일지를 시작 일시 순으로 정리한 한국어 보고서로 바꿔 주세요. 각 모임 날짜, 장소, 관찰 주제, 참석 인원, 종료 시각을 밝혀 주세요.",
        "공연 기록 {keys}를 바탕으로 예술 감독에게 보낼 짧은 메일을 써 주세요. 공연장별로 관객 의견을 인용하고 다음 공연에 유지할 점과 바꿀 점을 제안해 주세요.",
        "공연 {keys}의 빈 좌석 수와 빈 좌석 비율을 각각 구하고 전체 빈 좌석 수를 더해 주세요. 개수와 비율로 순위를 매기면 어떤 차이가 있는지 공연 번호와 함께 설명해 주세요.",
    ],
    "en": [
        "For {keys}, extract the venue, start time, duration and verbatim note in the requested order. Which pair had the closest starting times on the clock? Include all ties.",
        "Rank {keys} by attendance rate, showing both fractions and percentages. Then calculate the pooled rate and make the denominator explicit.",
        "Prepare a handover for the next volunteers using {keys}. Identify each topic and venue, then suggest two improvements they can try immediately. Tie each suggestion to a specific note by record ID.",
        "Extract {keys} into a JSON array with ID, venue, topic, day, starting time, duration, turnout and the difference between planned and actual attendance. Use only the records provided.",
        "Run {keys} again tomorrow in the requested order starting at 9 am. Preserve each duration and allow a 15-minute break between sessions. Give a timetable and one preparation step per session based on the feedback.",
        "For {keys}, compute person-minutes for each session from actual attendance and duration, then give the total in person-hours. Identify the largest contributor and show your arithmetic.",
        "The astronomy club is preparing a new round. For groups {keys} only, calculate how many people booked but did not attend, then convert the leaders' notes into a preparation checklist. Keep each group ID visible.",
        "Turn the observing logs {keys} into a chronological English bulletin. Include the day, venue, subject, headcount and calculated finish time for each entry.",
        "Write a short retrospective email to the artistic director using performance reports {keys}. Quote each audience note, name the venue and suggest what the next program should keep or change.",
        "Calculate the empty seats and vacancy rate for performances {keys}. Sum the empty seats, then explain how ranking by seat count differs from ranking by vacancy rate. Keep the performance IDs.",
    ],
}
