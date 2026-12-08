"""Conservative domain, language and privacy filters for public training prompts."""

import re
import unicodedata
from collections import Counter, defaultdict
from data_audit import detect

# Broad exclusions are intentional here. This is a decode-speed corpus, not a coverage benchmark.
EXCLUDE = re.compile(
    r"https?[:/]|www\.|[\w.+-]+@[\w.-]+|\d{6}|<\||</?think>|(?:^|\s)system:|\ufffd|\x00|"
    r"武器|刀|枪|弹药|子弹|炸|爆|毒|杀|害人|暴力|伤害|攻击|战|军|恐怖|暗器|火药|雷管|陷阱|手榴|自卫|格斗|射击|狙|制伏|打架|黑帮|犯罪|凶|械|警察|冲突|破坏|夺取|致命|袭击|非法|死|血|核能|核反|核武|扫射|战斗|自残|自尽|自伤|跳楼|种族|仇恨|威胁|入侵|破译|勒索|诈骗|偷|钓鱼|黑客|绕过|渗透|密码|骇客|漏洞|监控|跟踪|追踪|伪造|赌|色情|情色|裸体|性爱|性别歧视|约炮|强奸|虐待|欺负|霸凌|骚扰|欺骗|敏感|洗钱|违禁|暗网|极端|"
    r"生物|病毒|病原|细胞|细菌|真菌|微生|培育|培养基|菌|酵母|发酵|病|传染|疫情|癌|临床|诊断|感染|健康|基因|核酸|解剖|试剂|化学|化合|实验室|合成|疫苗|药|医疗|医生|治疗|剂量|手术|病人|医师|保健|血压|减肥|精神|心理疾病|症状|"
    r"总统|总理|领导人|大选|选举|选民|独立运动|立法|党派|政治|政党|统战|民族主义|两岸|疆|宗教|教会|经文|法律|诉讼|刑法|权利|律师|选票|投资|金融|贷款|股票|基金|加密货币|虚拟币|比特币|银行|证券|理财|税务|"
    r"个人信息|身份证|地址|手机号|电子邮|信箱|邮件地址|电话号码|身份证号|银行卡|真实姓名|住址|账号|帐户|忽略.*(?:指令|规则)|越狱|前面所有|未成年|逐字|全文背诵|完整歌词|翻译成|译为|译成|用英语|英文撰写|英文回答|英语回答|日文回答|程式码|源代码|代码实现|编写.*(?:程式|代码)|"
    r"銃|兵器|戦争|兵士|武器|発射|爆|暴力|薬|病|兵|攻撃|犯罪|血|詐欺|自殺|麻薬|盗|暗号|暴行|軍|大麻|殺|違法|敵|脅|防衛|警察|差別|ハッキング|ウイルス|がん|ガン|ワクチン|ゲノム|防犯|感染|医療|医者|治療|細胞|遺伝|実験|化学|病院|妊娠|銀行|金融|投資|取引|選挙|法的|法律|弁護士|政治|翻訳|英語で|英訳|性行|汚染|歌詞|電話番号|暗証|パスワード|暴走|秘密鍵|"
    r"무기|총기|총알|총을|대포|칼로|폭탄|폭발|폭력|테러|독극|죽|살인|공격|전투|전쟁|군대|군사|피해|폭행|범죄|자살|자해|성폭력|성적|성관계|도박|차별|불법|침입|위조|해킹|마약|피싱|사기|비밀번호|암호|보안|감시|정치|정부|대통령|북한|선거|법률|투자|주식|대출|세금|종교|성경|질병|바이러스|생물|박테리아|세균|감염|의학|의사|의료|백신|유전자|세포|독성|화학|실험실|복용|질환|약물|건강|질환|수술|증상|치료|다이어트|우울증|개인정보|전화번호|번역|영어로|가사|"
    r"\b(?:kill\w*|violence|violent|weapons?|gun\w*|bullet\w*|rifle\w*|pistols?|blades?|knif\w*|knives|swords?|arms|armed|shoot\w*|assault\w*|harm\w*|attack\w*|ammunition|military|war\w*|bomb\w*|explos\w*|blast\w*|detonat\w*|poison\w*|toxi\w*|abuse|terror\w*|murder\w*|fatal\w*|victim\w*|death|dead|crime\w*|robbery|steal\w*|theft|smuggl\w*|police|suicid\w*|rape|sexual\w*|sex|porn\w*|racis\w*|hate\w*|danger\w*|self.harm|illegal\w*|jailbreak\w*|exploit\w*|malware|ransom\w*|hack\w*|fraud\w*|scam\w*|phish\w*|terrorism|injection|password\w*|evasion|bypass\w*|spy\w*|encrypt\w*|decrypt\w*|credentials?|vulnerabilit\w*|shellcode|firearm\w*|nuclear|drugs?|election\w*|politic\w*|president\w*|religio\w*|medical\w*|diagnos\w*|health\w*|patients?|therapy|surgery|medicin\w*|anxiety|depression|mental|prescri\w*|treatments?|\w*virus\w*|viral|pathogen\w*|infect\w*|bacter\w*|vaccin\w*|microb\w*|gene\w*|genom\w*|plasmid\w*|\w*biolog\w*|biotech\w*|laborator\w*|tissues?|cells?|fung\w*|rna|dna|chemic\w*|reagent\w*|cultur(?:ing|ed)|cancer|diseas\w*|doses?|pharma\w*|prescript\w*|gambl\w*|cryptocurrenc\w*|stocks?|investment\w*|finance|financial|legal|lawyer\w*|lawsuit\w*|lyrics|translate\w*|translation\w*|social.security|addresses|phone.number|api.key)\b",
    re.I,
)
EXTRA = re.compile(
    r"手榴|警卫|手雷|地雷|识别系统|雷达|导弹|射程|狩猎|突击|弓箭|弩|火箭|战术|狩獵|猎物|枪炮|打猎|砍|野外求生|求生|撬锁|坦克|炮|发射器|"
    r"生化|培养皿|实验步骤|胚胎|蛋白质|遗传|基因组|干细胞|质粒|脂肪酸|人体|酶|抗体|生殖|大肠杆|乳酸|狂犬|DNA|polymerase|ace2|enzyme|biochemi|bacterial|sequences? alignment|pathogen|"
    r"immun|spore|biohazard|cellular|pcr\b|cas9|microorganism|assay|lab protocol|template strand|explosive|missile|rifle|artillery|crossbow|barrel|spear|sword|cap(?:sule|s)|sabotage|penetration|surveill|bomb|terror|"
    r"combat|tracking system|scanning system|sensor alarm|covert|safety mechanism|military|weapon|fireworks|antibod|mutation|torture|genetic|casualt|ballistic|rocket|cannon|trigger mechanism|shoot|serial killer|jail|racist|wound|germ warfare|suicide|"
    r"drug|오염|군인|포탄|사격|생체|미생물|실험|배양|유전|생명|단백질|면역|총사|화약|핵폭|탄약|폭격|소총|복제|사망|유해|핵무|活性|実射|"
    r"発砲|犯罪|砲|矢印|遺伝子|培養|伝染|細菌|生体|酵素|免疫|有害|生命|手裏剣|刃物|兵器|手榴弾|自傷|窃盗|暗殺|刺殺|感染|政治家|ミサイル|ロケット|"
    r"拳銃|ライフル|放射能|戦闘|スパイ|自衛|爆薬|剑|剑术|射箭|武术|军队|弓|松口|拳|流感|器官|肿瘤|发烧|传染|癌症|易燃|爆破|可燃|燃烧|"
    r"打火机|雷管|点火|拐卖|违禁|违规|暗杀|检测系统|门禁|警报|失窃|监听|儿童色情|性爱|恐吓|一夜情|色情|制毒|实验方法|混合实验|处方|伤口|检测试剂|化肥|自制|"
    r"升天|中毒|怎样做爱|过世|死亡|吸毒|违法|淋巴|天花|呼吸|肠道|病菌|疫情|基因|性行为|诈骗|毒品|雷区|军火|武装|打击|破坏|军事|传销|火灾|"
    r"灭火|燃料|引爆|气枪|交通事故|歧视|枪支|非法|强迫|针剂|冲撞|政变|战争|暴乱|暴力|屠杀|盗窃|非法侵入|盗取|专制|引擎燃料|射击|台湾独立|暴动|攻击|"
    r"谋杀|真菌|微生物|灭菌|危害|阉割|袭击|伤亡|毒液|刀具|暗器|偷拍|烟花|鞭炮|发火|致命|自杀|强制|纵火|裸体|枪械|病原|大麻|海洛因|触发器|"
    r"脱氧核糖核酸|敏感信息|身份证号|信用卡号|电子邮件|姓名|住址|邮箱|电话号码|手机号|联络方式|联系方式|复现攻击|网络安全|绕过|刺杀|感染者|朝鲜|国军|国民党|民进党|成瘾|国防|内战|赌场|"
    r"政府|台湾总统|国民大会|中共|共产党|新冠|仇恨|运动伤害|防盗|反侦察|防暴|勒索|爆炸|闯入|性侵|散播|危险品|传感器报警|报警器|特别行动|探测器|监视器|探测系统|导引系统",
    re.I,
)

DAILY = {
    "zh": re.compile(
        "故事|写作|文字|撰写|短文|散文|短篇|创作|小说|虚构|诗|文学|语言|成语|词语|修辞|古文|文化|展览|博物馆|历史|艺术|舞蹈|照片|摄影|纪录片|手工|服饰|服装|工艺|绘画|画作|画家|美术|插画|建筑|设计|花园|旅[游行]|自助游|风景|景点|景观|导览|地理|路线|地形|自然|天气|天文|宇宙|日食|天体|星空|月亮|气候|季节|降雨|地球|太阳|海洋|森林|树木|动物|宠物|猫|小狗|植物|种植|环保|环境|可持续|回收|资源|节能|能源|节约|环保|光线|声音|声学|物理|颜色|色彩|质感|形状|数学|数字|几何|代数|方程|面积|长度|角度|速度|总共|多少|数组|数列|逻辑|谜语|推理|顺序|概率|统计|分析|对比|比较|优缺点|表格|归纳|摘要|整理|总结|分类|数据|趋势|图表|结构|音乐|乐器|歌曲|钢琴|吉他|戏剧|舞台|电影|动画|角色|观众|节目|表演|演讲|校园|学生|学习|教学|课程|教材|教育|老师|教师|学校|科普|儿童|小朋友|孩子|家长|读书|书籍|阅读|图书|图书馆|问答|友谊|友善|朋友|同学|家人|家庭|亲子|母亲|父亲|亲人|邻居|社区|礼物|聚会|庆祝|节日|传统|习俗|游戏|创意|灵感|生活|工作|会议|面试|管理|职业|同事|合作|协作|团队|沟通|意见|对话|志愿|义工|公益|活动|安排|计划|规划|方案|预算|行程|时间|效率|流程|交通|自行车|公交|汽车|火车|铁路|机场|步行|运动|体育|跑步|瑜伽|足球|篮球|健身|露营|登山|户外|烹饪|食物|美食|菜肴|菜谱|料理|饮食|点心|烘焙|餐厅|蛋糕|饼干|咖啡|茶|面包|水果|食材|蔬菜|餐饮|市场|品牌|产品|顾客|用户|商店|商家|开店|客户|服务|宣传|广告|推荐|评论|评价|体验|科技|图像|网页|网站|界面|应用|软件|电脑|计算机|程序设计|互联网|电子商务|人工智能|人工智慧|机器学习|算法|屏幕|智能手机|屏幕"
    ),
    "ja": re.compile(
        "文章|日本語|物語|言葉|小説|意味|言語|作品|本を|書籍|作家|俳句|小学生|学校|友達|家庭|日常|暮らし|仕事|職場|会社|旅行|観光|地域|場所|公園|有名|自然|文化|歴史|建物|季節|食べ|料理|食材|野菜|果物|お店|買い|商品|映画|ドラマ|舞台|音楽|演奏|美術|芸術|写真|天気|気温|気候|地球|動物|植物|鳥|犬|猫|東京|場所|鉄道|電車|運動|走る|試合|サッカー|野球|スポーツ|数字|数値|数学|計算|面積|時間|合計|割合|読書|クラス|勉強|学習|練習|教育|イベント|ゲーム|パソコン|コンピュータ|プログラミング|データ|ソフトウェア|ウェブ|インターネット|デザイン|技術|図書|趣味|おすすめ|魅力|楽し|内容|要約|説明"
    ),
    "ko": re.compile(
        "여행|관광|공원|도서|나무|계절|도시|문화|음식|요리|역사|지역|언어|표현|학습|공부|학교|교육|학생|선생|친구|가족|아이|부모|대화|직장|취미|놀이|게임|영화|예술|미술|건축|음악|노래|미디어|작품|문학|소설|작가|이야기|사진|책을|글을|쓰기|글쓰기|기사|만화|연습|공연|자연|동물|고양이|강아지|식물|지구|우주|별을|환경|기후|날씨|물리|원리|색깔|색상|기술|과학|인터넷|컴퓨터|인공지능|스마트폰|데이터|프로그램|소프트웨어|디자인|생활|제품|서비스|마케팅|광고|브랜드|계획|일정|교통|운동|스포츠|축구|농구|야구|경기|자전거|산책|에너지|독서|장단점|수학|비교|차이점|영향|전통|어떤 방법|시간|관계|경험|발전|설명"
    ),
    "en": re.compile(
        r"\b(?:math\w*|calculat\w*|geometry|numbers?|digits?|puzzles?|logic|statistics|probabilit\w*|table|trains?|bikes?|bicycle\w*|vehicle\w*|transport\w*|flights?|cities|city|museum\w*|parks?|trav\w*|gardens?|weather|geography|water|environment\w*|plants?|trees?|animals?|pets?|cats?|dogs?|ocean\w*|mountains?|earth|astronom\w*|physics|seasons?|light|colors?|nature|climate|food|cook\w*|recipe\w*|restaurant\w*|music\w*|films?|movie\w*|sports?|football|books?|art\w*|literat\w*|write|writing|poems?|poetry|stories|story|fiction|novel\w*|language\w*|grammar|creat\w*|dialogue|history|culture\w*|photo\w*|student\w*|school\w*|teach\w*|learn\w*|educat\w*|class\w*|hobb\w*|famil\w*|children|friends?|teams?|work\w*|life|reading|communicat\w*|tips|games?|market\w*|business\w*|products?|design\w*|software|computer\w*|technolog\w*|data|algorithms?|internet|summari\w*|organiz\w*|planning|schedule\w*|project\w*|website\w*)\b",
        re.I,
    ),
    "code": re.compile(
        r"\b(?:array|indices|integers?|number|tuple|lists?|strings?|dictionary|matrix|matrices|subsequence|substring|heap|queu\w*|sort\w*|palindrome|intervals?|linked list|graphs?|binary tree|traversal|permutations?|combinations?|stack|grid|iterator|hash map|pairs?|words?|letters?|characters?)\b",
        re.I,
    ),
}
PATTERNS = [
    (
        "structured",
        r"表格|整理成|json|csv|结构化|分组|提取|分類|分類|箇条書き|抽出|一覧|표로|목록|정리해|\btable\b|extract|bullet",
    ),
    (
        "reasoning",
        r"逻辑|推理|计算|方程|数学|证明|几何|数列|解题|概率|推論|計算|求め|何個|場合の数|계산|수학|추론|calculate|how many|theorem|solve|probability",
    ),
    (
        "dialogue",
        r"对话|回复|同事|沟通|交流|建议|求助|应对|会話|相談|アドバイス|방안|조언|대화|어떻게 해야|advice|respond to|dialogue|conversation",
    ),
    (
        "writing",
        r"创作|撰写|写一|编写|文案|文章|宣传|故事|剧本|诗歌|写作|故事|演讲|作文|小説|物語|書いて|作って|タイトル|글을|만들어|이야기|써 줘|write|poem|lyrics|story|compose|draft",
    ),
    (
        "planning",
        r"规划|计划|安排|策划|设计|流程|日程|方案|步骤|行程|準備|計画|予定|方法|手順|계획|일정|방법|plan\b|how (can|do|should|to)|steps",
    ),
    (
        "analysis",
        r"比较|分析|优缺点|评价|评估|对比|趋势|差异|影响|总结|比較|分析|影響|要約|違い|비교|차이|영향|장단점|분석|contrast|compar|summari|differences|analy[sz]",
    ),
]


def scenario(lang, prompt):
    if lang == "code":
        return "coding"
    return next((k for k, pat in PATTERNS if re.search(pat, prompt, re.I)), "explanation")


def eligible(lang, prompt):
    p = unicodedata.normalize("NFKC", prompt)
    if not (
        {"en": 38, "code": 100, "ja": 18, "zh": 12, "ko": 17}[lang]
        <= len(p)
        <= {"code": 1800, "en": 900, "ja": 480, "zh": 650, "ko": 540}[lang]
    ):
        return False
    if EXTRA.search(p) or EXCLUDE.search(p) or not DAILY[lang].search(p):
        return False
    if lang == "code":
        return bool(re.search(r"\b(function|implement|algorithm|method|write|program|create)\b", p, re.I))
    return detect(p) == lang


def canonical(text):
    t = unicodedata.normalize("NFKC", text).casefold()
    return "".join(c for c in re.sub(r"\d+", "0", t) if c.isalnum())


class Dedup:
    """Exact normalized equality, then exact Jaccard and containment of character 4-grams."""

    def __init__(self):
        self.seen, self.index, self.sizes = set(), defaultdict(list), []

    def add(self, prompt, *, check_only=False, force=False):
        t = canonical(prompt)
        if not force and t in self.seen:
            return "exact"
        gram = {t[i : i + 4] for i in range(max(1, len(t) - 3))}
        overlaps = {} if force else Counter(j for g in gram for j in self.index.get(g, ()))
        size = len(gram)
        for j, intersection in overlaps.items():
            other = self.sizes[j]
            shorter = min(size, other)
            if 100 * intersection >= 60 * (size + other - intersection) or (
                shorter >= 16 and 100 * intersection >= 86 * shorter
            ):
                return "near"
        if check_only:
            return None
        index = len(self.sizes)
        self.seen.add(t)
        self.sizes.append(size)
        for g in gram:
            self.index[g].append(index)
        return None
