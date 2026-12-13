"""Which words of a PERSON or COMPANY value identify the entity, compared accent- and case-insensitively."""
from __future__ import annotations

import re
import unicodedata

PERSON_STOPWORDS = frozenset({
    # Honorifics & name particles
    "el", "la", "los", "las", "de", "del", "y", "e", "sr", "sra", "srta", "don", "dona",
    "d", "dna", "mr", "mrs", "ms", "mx", "dr", "dra", "prof", "san", "santa", "van", "von",
    # Common 2-letter ES/EN function words that could collide with short tokens
    "al", "en", "un", "si", "no", "su", "se", "lo", "le", "me", "te", "ni", "es", "ya",
    "to", "of", "in", "on", "at", "by", "as", "is", "it", "or", "an", "we", "he", "be",
    "do", "so", "up", "my", "if", "us",
})

COMPANY_STOPWORDS = frozenset({
    "sociedad", "limitada", "anonima", "cooperativa", "limited", "company", "corp",
    "corporation", "group", "grupo", "servicios", "soluciones", "consultoria",
})

_NAME_WORD = {"PERSON": re.compile(r"[a-z]{2,}"), "COMPANY": re.compile(r"[a-z]{4,}")}
_STOPWORDS = {"PERSON": PERSON_STOPWORDS, "COMPANY": COMPANY_STOPWORDS}


def fold(text: str) -> str:
    """Lowercase and strip combining diacritics for robust comparison."""
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def name_words(value: str, entity_type: str) -> list[str]:
    """Return the folded words of a ``PERSON`` or ``COMPANY`` value that identify it.

    Titles, particles and short function words are dropped for a person; a company keeps
    words of four letters or more outside generic legal and sector terms.
    """
    stopwords = _STOPWORDS[entity_type]
    return [word for word in _NAME_WORD[entity_type].findall(fold(value)) if word not in stopwords]


_LEADING_HONORIFIC_RE = re.compile(
    r"^(?:(?:el|la)\s+)?(?:sr\.?\s+d\.?|sra\.?\s+d[nñ]a\.?|sr\.?|sra\.?|srta\.?|"
    r"d\.?|d[nñ]a\.?|d\.ª|don|do[nñ]a|dr\.?|dra\.?|prof\.?ª?|mr\.?|mrs\.?|ms\.?|mx\.?)\s+",
    re.IGNORECASE,
)

# Spanish (Spain, LatAm, Catalan/Basque/Galician) and English given-name -> nicknames/diminutives.
# All keys and values are ASCII-folded lowercase (matching ``fold()``).
GIVEN_TO_NICKNAMES: dict[str, tuple[str, ...]] = {
    # --- Spanish compound given names ---
    "jose maria": ("chema", "josema", "chemita"),
    "jose luis": ("joselu", "joseluis"),
    "jose manuel": ("josema",),
    "jose antonio": ("josean", "tono", "toni"),
    "jose miguel": ("josemi",),
    "jose ramon": ("joserra", "moncho"),
    "jose ignacio": ("nacho", "josei"),
    "jose carlos": ("joseca",),
    "jose francisco": ("josefran", "pepe"),
    "francisco javier": ("javi", "fran", "paco", "curro", "xavi"),
    "juan carlos": ("juancar", "juanca"),
    "juan jose": ("juanjo",),
    "juan manuel": ("juanma",),
    "juan antonio": ("juanan",),
    "juan francisco": ("juanfran",),
    "juan luis": ("juanlu",),
    "juan miguel": ("juanmi",),
    "juan pablo": ("juanpa",),
    "luis miguel": ("luismi",),
    "luis fernando": ("luisfer",),
    "miguel angel": ("miki", "miqui", "migue", "mangel"),
    "maria teresa": ("maite", "mayte", "tere", "marite"),
    "maria dolores": ("lola", "loli", "lolita", "loles", "mariloli", "marilola"),
    "maria carmen": ("maricarmen", "mamen", "carmela", "menchu", "mayca", "maica"),
    "maria del carmen": ("maricarmen", "mamen", "carmela", "menchu", "mayca", "maica"),
    "maria isabel": ("maribel", "marisa", "mabel", "isa"),
    "maria luisa": ("marisa", "marilu", "luisita"),
    "maria angeles": ("marian", "geles", "angie", "marangeles"),
    "maria de los angeles": ("marian", "geles", "angie"),
    "maria pilar": ("maripili", "pili", "pilarin", "piluca"),
    "maria del pilar": ("maripili", "pili", "pilarin", "piluca"),
    "maria jose": ("majo", "majose", "marijo", "coti", "coty"),
    "maria jesus": ("marichu", "maruchi", "chus", "chusa", "chusi"),
    "maria victoria": ("marivi", "vicky", "vicki", "viki", "toya"),
    "maria mercedes": ("merche", "meche", "merceditas"),
    "maria soledad": ("marisol", "sole"),
    "maria paz": ("maripaz",),
    "maria luz": ("mariluz",),
    "maria del mar": ("marimar",),
    "maria elena": ("malena", "marilena", "elenita"),
    "maria eugenia": ("maru", "euge", "kena"),
    "maria rosa": ("marisa", "rosi", "rosita", "marosa"),
    "rosa maria": ("rosamari", "rosi", "rosita"),
    "ana maria": ("anamari", "anita", "ani"),
    "ana belen": ("anabel", "ani"),
    "ana isabel": ("anabel", "anaisa", "ani"),
    # --- Spanish male given names ---
    "agustin": ("agus", "tino", "agustinito"),
    "alberto": ("berto", "alber", "beto", "tito", "albertito"),
    "alejandro": ("alex", "ale", "jano", "jandro", "sandro", "alejo"),
    "alfonso": ("poncho", "fonsi", "foncho", "alfonsito"),
    "alfredo": ("fredo", "alfre", "freddy", "fred"),
    "alvaro": ("alvarito", "alvarin", "varo"),
    "andres": ("andresito", "andresin", "andy"),
    "angel": ("angelito", "angelin", "gelo", "gelin"),
    "antonio": ("toni", "tony", "tono", "tonin", "tonito", "anton", "tete", "nete"),
    "arturo": ("artur", "arturito", "turo"),
    "augusto": ("gus", "tito"),
    "benjamin": ("benja", "benji", "ben"),
    "bernardo": ("berni", "berny", "nardo", "bernie"),
    "borja": ("borjita",),
    "brais": ("brai", "braisito"),
    "bruno": ("brunito",),
    "carlos": ("carlitos", "charly", "charlie", "carli", "carlete", "caco"),
    "cesar": ("cesitar", "cesarin"),
    "christian": ("cris", "chris"),
    "cristian": ("cris", "chris"),
    "cristobal": ("tobal", "cris", "tito"),
    "damian": ("dami", "damiancito"),
    "daniel": ("dani", "danito", "dan", "danny"),
    "david": ("davi", "davicito", "dave", "davy"),
    "diego": ("dieguito", "dieguin"),
    "domingo": ("mingo", "domi", "dominguito"),
    "eduardo": ("edu", "lalo", "edito", "eddie", "eddy"),
    "emilio": ("milo", "emi", "emilito"),
    "enrique": ("quique", "kike", "kiko", "quico", "enri", "enriquito", "riqui", "ricky"),
    "ernesto": ("neto", "ernes", "ernie", "tito"),
    "esteban": ("teban", "steve"),
    "eugenio": ("geno", "uge", "euge"),
    "eulalio": ("lalo", "lalito"),
    "evaristo": ("varis", "tito"),
    "fabian": ("fabi", "fabito"),
    "federico": ("fede", "quico", "kiko", "freddy"),
    "felipe": ("pipe", "feli", "felipito", "pipo"),
    "felix": ("feli", "felixin"),
    "fermin": ("fermi",),
    "fernando": ("fer", "nando", "nandito", "fernandito", "fernan"),
    "francisco": (
        "paco", "paquito", "paquin", "curro", "currito", "fran", "quico", "kiko",
        "pachi", "patxi", "pancho", "cisco", "chisco", "frasco", "xisco",
    ),
    "gabriel": ("gabi", "gaby", "gabri", "gabito"),
    "gerardo": ("gera", "gerry", "jerry"),
    "german": ("germancito",),
    "gonzalo": ("gonza", "chalo", "gonzalito"),
    "gregorio": ("goyo", "goyito", "greg"),
    "guillermo": ("guille", "memo", "willy", "willie", "guillermito"),
    "gustavo": ("gus", "tavo", "tavito"),
    "hector": ("tito", "hectorin"),
    "hernan": ("herni",),
    "horacio": ("horacito", "lacho"),
    "hugo": ("huguito", "huguin"),
    "humberto": ("beto", "tito"),
    "ignacio": ("nacho", "nachito", "nachin", "inaki"),
    "iker": ("iki", "ikerin"),
    "isidro": ("isi", "chilo"),
    "ismael": ("isma", "maelo"),
    "ivan": ("ivancito", "ivanchu", "ivi"),
    "jacinto": ("chinto", "cinto"),
    "jaime": ("jaimito", "jimmy"),
    "javier": ("javi", "javito", "xavi", "javichu"),
    "jeronimo": ("jero", "momo", "jerry"),
    "jesus": ("chucho", "chus", "suso", "chuchi", "jesulin", "jesu"),
    "joaquin": ("quino", "ximo", "joaco", "joaquinito", "kimo"),
    "jonatan": ("joni", "jony", "jon"),
    "jonathan": ("joni", "jony", "jon", "johnny"),
    "jorge": ("jorgito", "coco", "coque", "koke"),
    "jose": ("pepe", "pepito", "pepin", "pepo", "joselito", "josito", "chepe"),
    "juan": ("juanito", "juanin", "juancho", "juani", "juancito"),
    "julian": ("juli", "juliancito"),
    "julio": ("julito", "juli", "julin"),
    "lazaro": ("lacho", "lazarito"),
    "leandro": ("leo", "lea", "leandrito"),
    "leonardo": ("leo", "nardo", "leito"),
    "leopoldo": ("leo", "polo", "poldo"),
    "lorenzo": ("loren", "lencho", "chencho", "enzo", "lorencito"),
    "lucas": ("luquitas", "luqui"),
    "luciano": ("lucho", "luci", "chano"),
    "luis": ("luisito", "luisin", "lucho", "wicho", "luichi"),
    "manuel": ("manolo", "manolin", "manolito", "manu", "lolo", "lolito", "nelo", "manel"),
    "marcelo": ("marce", "chelo", "marcelito"),
    "marcos": ("marquitos", "marqui"),
    "mariano": ("nano", "marianito"),
    "mario": ("marito", "mariete"),
    "martin": ("tincho", "martinito", "marti"),
    "mateo": ("teo", "mati", "mateito"),
    "mauricio": ("mauri", "mauro", "mau"),
    "maximiliano": ("maxi", "max"),
    "maximo": ("maxi", "max"),
    "miguel": ("miki", "miqui", "miguelin", "miguelito", "migue"),
    "moises": ("moi", "moy"),
    "nereo": ("neri",),
    "nestor": ("nesti",),
    "nicolas": ("nico", "colacho", "nicolaito", "nick", "nicky"),
    "octavio": ("tavo", "tavi"),
    "oliver": ("oli", "ollie"),
    "orlando": ("lando", "orli"),
    "oscar": ("osquitar", "oscarin"),
    "pablo": ("pablito", "pablin", "pol", "pau"),
    "patricio": ("pato", "patri", "pat"),
    "paulino": ("pauli", "lino"),
    "pedro": ("perico", "pedrito", "pedrin", "periquin", "pete"),
    "pelayo": ("pela", "layo"),
    "placido": ("placi",),
    "rafael": ("rafa", "rafita", "fali", "falete", "rafi"),
    "ramiro": ("rami", "ramirito"),
    "ramon": ("moncho", "ramoncito", "ramonin", "monchi"),
    "raul": ("raulito", "raulin"),
    "ricardo": ("richi", "richy", "ricky", "rica", "ricardito", "richie", "rick"),
    "roberto": ("rober", "beto", "tito", "robertito", "bobby", "rob", "bob"),
    "roc": ("roquet",),
    "rodolfo": ("fito", "rodo", "rudy"),
    "rodrigo": ("rodri", "rodriguin", "rorro"),
    "rogelio": ("roge", "chelo"),
    "roman": ("romancito",),
    "ruben": ("rubi", "rubencito", "rubencho"),
    "salvador": ("salva", "chava", "salvita", "chavita"),
    "samuel": ("samu", "sam", "sammy"),
    "sancho": ("sanchito",),
    "santiago": ("santi", "tiago", "yago", "chago", "santito"),
    "santos": ("santi",),
    "saturnino": ("satu", "nino"),
    "sebastian": ("sebas", "sebastiancito", "tian", "basti"),
    "sergio": ("sergi", "checho", "sergito"),
    "severino": ("seve", "nino"),
    "simon": ("simoncito",),
    "tadeo": ("teo", "tai", "tade"),
    "teodor": ("teo", "teito"),
    "teodoro": ("teo", "doro", "teito"),
    "timoteo": ("timo", "teo", "tim", "timmy"),
    "tomas": ("tomi", "tomy", "tomasin", "tomasito", "tom", "tommy"),
    "valentin": ("valen", "tino"),
    "valentino": ("valen", "tino"),
    "valerio": ("vale",),
    "vicente": ("chente", "vicen", "tito", "vicentito", "vicentin", "vince"),
    "victor": ("viti", "vic", "victorin", "vito"),
    "xavier": ("xavi", "xabi"),
    "xuan": ("xuanin",),
    "yeray": ("yera",),
    # --- Spanish female given names ---
    "alejandra": ("ale", "alex", "jandra", "sandra"),
    "alicia": ("ali", "alici", "licha"),
    "amparo": ("ampi", "amparito"),
    "ana": ("anita", "ani", "anuca", "anuka", "annie"),
    "andrea": ("andre", "andi", "andy", "andreita"),
    "angela": ("angi", "angie", "angelita", "gela"),
    "angeles": ("geles", "angie", "angelita", "ange"),
    "antonia": ("toni", "tona", "tonita", "antonieta", "tota"),
    "araceli": ("celi", "cheli", "aracelita"),
    "asuncion": ("asun", "choni", "susi"),
    "aurelia": ("leli", "auri", "aure"),
    "aurora": ("auri", "aurorita"),
    "barbara": ("barbi", "barby", "babi", "barb"),
    "beatriz": ("bea", "beti", "bety", "betty", "beita"),
    "begona": ("bego", "begonita"),
    "belen": ("beli", "belencita"),
    "blanca": ("blanqui", "blanquita"),
    "camila": ("cami", "mila", "camilita"),
    "candela": ("cande", "candelita"),
    "carla": ("carlita", "carli"),
    "carmen": ("carmela", "carmencita", "carmina", "mamen", "menchu", "melita"),
    "carolina": ("caro", "carol", "carito", "lina", "carolinita"),
    "catalina": ("cata", "caty", "kati", "katy", "cati", "lina", "cat"),
    "cecilia": ("ceci", "cecy", "chila"),
    "celia": ("celi", "celita"),
    "cintia": ("cinti", "cindy"),
    "clara": ("clarita", "clari"),
    "claudia": ("clau", "claudita"),
    "concepcion": ("concha", "conchi", "conchita", "conchu", "chon", "choni"),
    "consuelo": ("chelo", "chelito", "consu"),
    "cristina": ("cris", "tina", "cristi", "cristinita", "tinita"),
    "daniela": ("dani", "danita", "nela"),
    "debora": ("debi", "debby", "deb"),
    "diana": ("diani", "dianita"),
    "dolores": ("lola", "loli", "lolita", "loles", "lolis", "dolo"),
    "elena": ("elenita", "lena"),
    "elisa": ("eli", "ely", "lisa", "elisita"),
    "elisabet": ("eli", "lisa", "beth", "liz"),
    "elizabeth": ("eli", "eliza", "liz", "lizzie", "beth", "betty", "lisa"),
    "elvira": ("viri", "elvi", "elvirita"),
    "emilia": ("emi", "mila", "emilita"),
    "encarnacion": ("encarna", "encarni", "encarnita"),
    "esperanza": ("espe", "espi", "lancha"),
    "estefania": ("estefi", "fani", "fany", "steph", "steffi"),
    "ester": ("esti", "estercita"),
    "esther": ("esti", "esthercita"),
    "estrella": ("estrellita", "estre"),
    "eugenia": ("euge", "maru", "genia", "kena"),
    "eulalia": ("lali", "lalia", "laia", "lala", "yaya"),
    "eva": ("evita", "evi"),
    "fatima": ("fati", "fatimita"),
    "fernanda": ("fer", "nanda", "fernandita"),
    "florencia": ("flor", "flori", "florencita"),
    "francisca": (
        "paqui", "paquita", "paca", "fran", "kika", "quica",
        "pancha", "panchita", "cisca", "curra", "fanny",
    ),
    "gabriela": ("gabi", "gaby", "gabri", "gabita"),
    "gema": ("gemi", "gemita"),
    "gloria": ("glori", "glorita", "yoya"),
    "graciela": ("chela", "graci", "gracielita"),
    "guadalupe": ("lupe", "lupita", "pita"),
    "helena": ("hele", "lena", "helen"),
    "ignacia": ("nacha", "nachi"),
    "ines": ("inesita", "ine"),
    "inmaculada": ("inma", "macu", "inmita"),
    "irene": ("ire", "irenita"),
    "irune": ("iru", "nuni"),
    "isabel": ("isa", "isabelita", "chabela", "chabe", "belita", "maribel", "izzy", "bella"),
    "isaura": ("isa", "sauri"),
    "jessica": ("jesi", "jess", "jessi", "jessie"),
    "jimena": ("jime", "mena"),
    "joaquina": ("quina", "quini", "joaqui"),
    "josefa": ("pepa", "pepi", "pepita", "fina", "finita", "chepa", "chepita", "josefina"),
    "josefina": ("fina", "finita", "pepa", "pepi", "pepita", "fifi", "josie"),
    "julia": ("juli", "julita"),
    "juliana": ("juli", "julianita"),
    "laura": ("lauri", "laurita", "lau", "lali"),
    "leandra": ("lea", "leandrita"),
    "leire": ("lei", "leiri", "leri", "leirita"),
    "leocadia": ("leoca", "cadi", "leo"),
    "leticia": ("leti", "lety", "leticita"),
    "lidia": ("lidi", "lidita"),
    "liliana": ("lili", "lily", "lila"),
    "lorena": ("lore", "lorenita"),
    "lourdes": ("lulu", "lour", "lurdes"),
    "lucia": ("luci", "lucy", "luchi", "lulu", "lucita"),
    "luisa": ("luisita", "lucha", "lulu"),
    "macarena": ("maca", "maqui", "macarenita"),
    "magdalena": ("magda", "malena", "lena", "magdalenita"),
    "manuela": ("manoli", "manolita", "lola", "loli", "manu", "nela"),
    "marcela": ("marce", "chela", "marcelita"),
    "margarita": ("marga", "margari", "margo", "margot", "maggie", "meg"),
    "maria": ("mari", "mary", "maruja", "marujita", "marita", "mery"),
    "mariana": ("mari", "marian", "nana", "marianita"),
    "marina": ("mari", "marinita"),
    "marta": ("martita", "marti", "martucha", "martuka"),
    "martina": ("marti", "tina", "martinita"),
    "matilde": ("mati", "maty", "matildita", "tilly"),
    "melania": ("meli", "mela", "mel"),
    "melisa": ("meli", "mel"),
    "mercedes": ("merche", "meche", "merchi", "merceditas"),
    "milagros": ("mila", "mili", "milagritos"),
    "miriam": ("miri", "mimi"),
    "monica": ("moni", "mony", "moniquita"),
    "monserrat": ("montse", "monse", "montsita"),
    "montserrat": ("montse", "monse", "montsita"),
    "nadia": ("nadi", "nadita"),
    "natalia": ("nati", "naty", "nata", "nat", "natalita"),
    "natividad": ("nati", "naty"),
    "nelida": ("neli", "nely"),
    "nerea": ("nere", "neri", "nereita"),
    "nieves": ("nievecitas", "nievi"),
    "noelia": ("noe", "noeli", "noelita"),
    "noemi": ("noe", "noemita"),
    "nuria": ("nuri", "nurita"),
    "odelia": ("odi",),
    "ofelia": ("ofe", "feli"),
    "olalla": ("lala", "olallita"),
    "olga": ("olguita", "olgui"),
    "paloma": ("palo", "palomita"),
    "paola": ("pao", "paolita"),
    "patricia": ("patri", "pato", "paty", "patty", "pat"),
    "paula": ("pauli", "paulita", "pau"),
    "penelope": ("penny",),
    "pilar": ("pili", "pilarin", "pilarica", "piluca", "pilarita", "pilu"),
    "purificacion": ("puri", "pura", "purita"),
    "rafaela": ("rafa", "fali", "rafi", "rafita"),
    "ramona": ("moncha", "ramonita"),
    "raquel": ("raque", "raquelita", "kela", "kelly"),
    "rebeca": ("rebe", "becky", "becca"),
    "regina": ("regi", "gina"),
    "remedios": ("reme", "remes", "remis"),
    "roberta": ("robi", "rober", "bobbie"),
    "rocio": ("roci", "rociito", "chio"),
    "romina": ("romi", "romy"),
    "rosa": ("rosi", "rosy", "rosita", "rochi"),
    "rosalia": ("rosi", "lia", "rosalita"),
    "rosario": ("charo", "charito", "chari", "rosi", "rosarito"),
    "salome": ("salo",),
    "samira": ("sami", "samy"),
    "sandra": ("sandri", "sandrita", "sandy"),
    "sara": ("sarita", "sari", "sarucha"),
    "silvia": ("silvi", "silvita"),
    "sofia": ("sofi", "sofy", "sofita"),
    "soledad": ("sole", "chole", "marisol", "solita"),
    "sonia": ("soni", "sonita"),
    "susana": ("susi", "susy", "susanita", "sue"),
    "tamara": ("tami", "tamy", "tam"),
    "tatiana": ("tati", "taty", "tania"),
    "teresa": ("tere", "teresi", "teresita", "tete", "maite", "mayte"),
    "ursula": ("ursu", "sula"),
    "valentina": ("valen", "vale", "tina"),
    "valeria": ("vale", "val", "valerita"),
    "vanesa": ("vane", "vani", "vanesita"),
    "vanessa": ("vane", "vani", "vanessita"),
    "veronica": ("vero", "verito", "roni", "ronnie"),
    "victoria": ("vicky", "vicki", "viki", "vito", "toya", "vic"),
    "violeta": ("viole", "viola", "violetita"),
    "virginia": ("virgi", "vicky", "ginny"),
    "viviana": ("vivi", "viv", "vivian"),
    "yolanda": ("yoli", "yoly", "yola", "yolandita"),
    "zaira": ("zai",),
    "zorina": ("zori",),
    # --- English given names ---
    "abigail": ("abby", "gail"),
    "alexander": ("alex", "xander", "sandy"),
    "alexandra": ("alex", "lexi", "sandra", "allie"),
    "allison": ("ally", "allie"),
    "amanda": ("mandy", "amy"),
    "andrew": ("andy", "drew"),
    "anthony": ("tony",),
    "catherine": ("cate", "catie", "cathy", "cat", "kate", "katie"),
    "charles": ("charlie", "chuck", "chas"),
    "christina": ("chris", "chrissy", "tina"),
    "christine": ("chris", "chrissy", "tina"),
    "christopher": ("chris", "topher", "kit"),
    "deborah": ("deb", "debbie", "debby"),
    "donald": ("donnie",),
    "dorothy": ("dot", "dottie", "dolly"),
    "edward": ("ed", "eddie", "ted", "teddy", "ned"),
    "eleanor": ("ellie", "nora", "nell"),
    "frederick": ("fred", "freddy", "rick"),
    "gregory": ("greg",),
    "henry": ("hank", "harry", "hal"),
    "jacqueline": ("jackie",),
    "james": ("jim", "jimmy", "jamie"),
    "jennifer": ("jen", "jenny"),
    "john": ("johnny", "jack", "jon"),
    "joseph": ("joe", "joey"),
    "katherine": ("kate", "katie", "kathy", "kat", "kay", "kitty"),
    "kenneth": ("ken", "kenny"),
    "kimberly": ("kim", "kimmy"),
    "lawrence": ("larry", "laurie"),
    "madeline": ("maddie", "maddy"),
    "margaret": ("maggie", "meg", "peggy", "marge", "margie", "greta"),
    "matthew": ("matt", "matty"),
    "melissa": ("mel", "missy"),
    "michael": ("mike", "mikey", "mick", "mickey"),
    "natalie": ("nat",),
    "nicholas": ("nick", "nicky"),
    "olivia": ("liv", "livvy", "ollie"),
    "patrick": ("pat", "paddy"),
    "peter": ("pete", "petey"),
    "rachel": ("rae",),
    "raymond": ("ray",),
    "rebecca": ("becky", "becca", "bec"),
    "richard": ("rick", "rich", "dick", "ricky", "richie"),
    "robert": ("rob", "bob", "bobby", "robbie", "bert"),
    "ronald": ("ron", "ronnie"),
    "samantha": ("sam", "sammy"),
    "stephanie": ("steph", "steffi"),
    "stephen": ("steve", "stevie"),
    "steven": ("steve", "stevie"),
    "susan": ("sue", "susie", "suzy"),
    "thomas": ("tom", "tommy"),
    "timothy": ("tim", "timmy"),
    "valerie": ("val",),
    "william": ("will", "bill", "billy", "willy", "liam"),
}

NICKNAME_TO_GIVEN: dict[str, frozenset[str]] = {}
_rev: dict[str, set[str]] = {}
for _given, _nicks in GIVEN_TO_NICKNAMES.items():
    for _nick in _nicks:
        _rev.setdefault(_nick, set()).add(_given)
NICKNAME_TO_GIVEN = {k: frozenset(v) for k, v in _rev.items()}
del _rev, _given, _nicks, _nick

# Words that are common Spanish/English prose words and must NEVER match when lowercase,
# even in all-lowercase documents (and receive extra context checks when capitalized).
COMMON_LOWERCASE_AMBIGUOUS: frozenset[str] = frozenset({
    "al", "ala", "alba", "ale", "amparo", "ana", "angel", "angeles", "ara", "aro", "art",
    "asuncion", "aurora", "belen", "ben", "bet", "bill", "blanca", "bob", "cara", "carmen",
    "caro", "cat", "chase", "che", "chica", "chico", "chuck", "cid", "clara", "col",
    "concepcion", "concha", "consuelo", "cruz", "curro", "dan", "dar", "dean", "domingo",
    "don", "dot", "drew", "ed", "ele", "encarnacion", "esperanza", "estrella", "eva", "fe",
    "fer", "fina", "flor", "frank", "gene", "gil", "gloria", "grace", "grant", "guy", "hope",
    "inmaculada", "ira", "jack", "jesus", "joy", "julio", "kit", "leo", "leon", "lila",
    "lina", "luz", "mar", "mark", "martin", "max", "may", "mercedes", "mil", "milagros",
    "min", "natividad", "ned", "nena", "nene", "nick", "nieves", "nina", "nino", "ola",
    "palo", "paloma", "paro", "pat", "pato", "paz", "pena", "pilar", "pita", "pol", "pura",
    "purificacion", "ray", "remedios", "rey", "rica", "rob", "rocio", "rosa", "rosario",
    "rose", "sal", "salvador", "sam", "santiago", "santos", "ser", "sol", "soledad", "sue",
    "ted", "tin", "tina", "tino", "tom", "tono", "val", "vale", "van", "ver", "victoria",
    "viola", "will",
})

_COMPOUND_GIVEN_NAMES: frozenset[str] = frozenset(
    k for k in GIVEN_TO_NICKNAMES if " " in k
) | frozenset({
    "carlos andres", "carlos alberto", "andres felipe", "pedro jose", "pedro luis",
    "angel luis", "luisa fernanda", "carmen maria", "francisco jose", "juan david",
    "luis alberto", "jose alberto", "jose javier", "jose angel",
})

_DIMINUTIVE_SUFFIXES = (
    "ito", "ita", "itos", "itas", "in", "ina", "illo", "illa", "ete", "eta", "et", "ico", "ica",
)


def extract_given_names(canonical: str) -> tuple[str, ...]:
    """Extract folded given-name forms from a person's canonical name.

    Handles leading honorifics, ``Surname, Given`` comma-inverted names, and Spanish
    compound given names (e.g. ``María Teresa García`` -> ``('maria teresa', 'maria', 'teresa')``;
    ``José María García`` -> ``('jose maria', 'jose')``).
    """
    clean = _LEADING_HONORIFIC_RE.sub("", canonical.strip()).strip()
    if not clean:
        return ()
    if "," in clean:
        given_part = clean.split(",", 1)[1].strip()
        tokens = _NAME_WORD["PERSON"].findall(fold(given_part))
    else:
        tokens = _NAME_WORD["PERSON"].findall(fold(clean))
    if not tokens:
        return ()

    out: list[str] = []
    # Check 3-word and 2-word Spanish compound given names (e.g. "maria del carmen", "jose maria")
    if len(tokens) >= 3 and " ".join(tokens[:3]) in _COMPOUND_GIVEN_NAMES:
        comp = " ".join(tokens[:3])
        out.append(comp)
        if tokens[0] not in PERSON_STOPWORDS:
            out.append(tokens[0])
        if tokens[0] == "maria" and tokens[2] not in PERSON_STOPWORDS:
            out.append(tokens[2])
    elif len(tokens) >= 2 and " ".join(tokens[:2]) in _COMPOUND_GIVEN_NAMES:
        comp = " ".join(tokens[:2])
        out.append(comp)
        if tokens[0] not in PERSON_STOPWORDS:
            out.append(tokens[0])
        # For "María <FeminineName>", the second word is commonly used alone ("Teresa", "Dolores").
        # Avoid adding "maria" alone for male "José María".
        if tokens[0] in ("maria", "ana", "rosa", "francisco") and tokens[1] not in PERSON_STOPWORDS:
            out.append(tokens[1])
    else:
        if tokens[0] not in PERSON_STOPWORDS:
            out.append(tokens[0])

    return tuple(dict.fromkeys(out))


def person_nicknames(canonical: str) -> frozenset[str]:
    """Return folded first-name and dictionary nickname/diminutive tokens for ``canonical``."""
    given_forms = extract_given_names(canonical)
    result: set[str] = set()
    for form in given_forms:
        if " " not in form and len(form) >= 2 and form not in PERSON_STOPWORDS:
            result.add(form)
        for nick in GIVEN_TO_NICKNAMES.get(form, ()):
            if len(nick) >= 2 and nick not in PERSON_STOPWORDS:
                result.add(nick)
    return frozenset(result)


def is_productive_diminutive(candidate_folded: str, given_folded: str) -> bool:
    """Return True if ``candidate_folded`` is a regular ES/CAT diminutive of ``given_folded``."""
    if (
        len(given_folded) < 3
        or len(candidate_folded) < 4
        or candidate_folded == given_folded
        or candidate_folded in PERSON_STOPWORDS
        or candidate_folded in COMMON_LOWERCASE_AMBIGUOUS
    ):
        return False
    stems = [given_folded]
    if given_folded[-1] in "aeiou":
        stems.append(given_folded[:-1])
    if given_folded.endswith("c"):
        stems.append(given_folded[:-1] + "qu")
    elif given_folded.endswith(("ca", "co")):
        stems.append(given_folded[:-2] + "qu")
    elif given_folded.endswith(("ga", "go")):
        stems.append(given_folded[:-2] + "gu")
    for stem in stems:
        if len(stem) < 2:
            continue
        for suf in _DIMINUTIVE_SUFFIXES:
            if candidate_folded == stem + suf:
                return True
    return False
