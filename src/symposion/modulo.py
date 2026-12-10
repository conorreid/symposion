"""Native-language Modulo activation steering for Qwen3ForCausalLM (Eidolon & Zhaohun).

Unlike stock Modulo (which extracts vectors via English system prompts and expects a ChatML
chat_template), this module hooks directly onto `model.model.layers[l]` (unwrapping PEFT
adapters transparently) and extracts contrastive residual-stream directions directly from
authentic pre-610 Ancient Greek and pre-1279 Classical Chinese dialogue pairs.

Follows Modulo's empirical rails:
- Per-turn strength decay (0.85x)
- Strength clamping (max 15.0)
- Split-half cosine reliability diagnostics on every extracted vector
- Explicit control modes: `real`, `sham` (no hook), and `random` (norm-matched orthogonal/random unit vector)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.nn as nn

from symposion.purity import clean_grc, clean_zh


def unwrap_model(model: nn.Module) -> nn.Module:
    """Unwrap PEFT / wrapper layers to locate the underlying HF Qwen3 model."""
    for _ in range(4):
        get_base = getattr(model, "get_base_model", None)
        if not callable(get_base):
            break
        inner = get_base()
        if inner is model:
            break
        model = inner
    return model


def decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Return `model.model.layers` for Qwen3/Llama-style causal LMs (plain or PEFT-wrapped)."""
    base = unwrap_model(model)
    for path in ("model.layers", "model.decoder.layers", "layers"):
        obj: Any = base
        for part in path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return obj
    raise ValueError(f"Could not locate decoder layers on {type(base).__name__}")


@dataclass
class SteeringVector:
    name: str
    shade: str
    layer: int
    vector: torch.Tensor  # 1D float32 unit vector [hidden_size]
    description: str
    sign_convention: str
    split_half_cosine: float
    residual_rms: float
    n_pairs: int

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        pt_path = directory / f"{self.shade}__{self.name}__L{self.layer}.pt"
        meta_path = directory / f"{self.shade}__{self.name}__L{self.layer}.json"
        torch.save(self.vector.detach().cpu().float(), pt_path)
        meta = {
            "name": self.name,
            "shade": self.shade,
            "layer": self.layer,
            "description": self.description,
            "sign_convention": self.sign_convention,
            "split_half_cosine": round(self.split_half_cosine, 4),
            "residual_rms": round(self.residual_rms, 4),
            "n_pairs": self.n_pairs,
            "tensor_file": pt_path.name,
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return pt_path

    @classmethod
    def load(cls, meta_path: Path) -> "SteeringVector":
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        pt_path = meta_path.parent / meta["tensor_file"]
        vec = torch.load(pt_path, map_location="cpu", weights_only=True).float()
        vec = vec / (vec.norm() + 1e-8)
        return cls(
            name=meta["name"],
            shade=meta["shade"],
            layer=int(meta["layer"]),
            vector=vec,
            description=meta["description"],
            sign_convention=meta["sign_convention"],
            split_half_cosine=float(meta["split_half_cosine"]),
            residual_rms=float(meta["residual_rms"]),
            n_pairs=int(meta["n_pairs"]),
        )


@dataclass
class ActiveSteer:
    vector: SteeringVector
    strength: float
    mode: str = "real"  # "real" | "sham" | "random"
    random_dir: Optional[torch.Tensor] = None


class SteeringController:
    """Manages active steering hooks on a Qwen3 model with Modulo's 0.85x decay & clamping."""

    DECAY = 0.85
    MAX_STRENGTH = 15.0
    MIN_STRENGTH = 0.25

    def __init__(self, model: nn.Module):
        self.model = model
        self.layers = decoder_layers(model)
        self.active: dict[str, ActiveSteer] = {}
        self._handles: list[Any] = []

    def set(self, vec: SteeringVector, strength: float, mode: str = "real", seed: int = 42) -> None:
        clamped = max(-self.MAX_STRENGTH, min(self.MAX_STRENGTH, float(strength)))
        rand_dir = None
        if mode == "random":
            g = torch.Generator().manual_seed(seed)
            r = torch.randn(vec.vector.shape, generator=g, dtype=torch.float32)
            # Orthogonalize against the real direction so random control is strictly independent
            r = r - torch.dot(r, vec.vector.float()) * vec.vector.float()
            rand_dir = r / (r.norm() + 1e-8)
        self.active[vec.name] = ActiveSteer(vector=vec, strength=clamped, mode=mode, random_dir=rand_dir)

    def drop(self, name: str) -> None:
        self.active.pop(name, None)

    def clear(self) -> None:
        self.active.clear()

    def decay_turn(self) -> dict[str, float]:
        """Decay all active vectors by 0.85x after a generation turn; drop tiny residuals."""
        dropped = []
        for name, item in self.active.items():
            item.strength *= self.DECAY
            if abs(item.strength) < self.MIN_STRENGTH:
                dropped.append(name)
        for name in dropped:
            del self.active[name]
        return self.status()

    def status(self) -> dict[str, float]:
        return {k: round(v.strength, 3) for k, v in self.active.items()}

    def __enter__(self) -> "SteeringController":
        self._handles = []
        by_layer: dict[int, list[ActiveSteer]] = {}
        for item in self.active.values():
            if item.mode == "sham" or abs(item.strength) < 1e-6:
                continue
            by_layer.setdefault(item.vector.layer, []).append(item)

        for layer_idx, items in by_layer.items():
            def _make_hook(layer_items: list[ActiveSteer]) -> Callable:
                def _hook(_module: nn.Module, _inputs: Any, output: Any) -> Any:
                    is_tuple = isinstance(output, tuple)
                    hidden = output[0] if is_tuple else output
                    delta = torch.zeros(hidden.shape[-1], device=hidden.device, dtype=torch.float32)
                    for it in layer_items:
                        direction = it.random_dir if (it.mode == "random" and it.random_dir is not None) else it.vector.vector
                        # Modulo convention: strength=15 equals 1.0x typical token residual-stream L2 norm.
                        residual_l2 = it.vector.residual_rms * math.sqrt(hidden.shape[-1])
                        scale = (it.strength / self.MAX_STRENGTH) * residual_l2
                        delta = delta + direction.to(hidden.device, dtype=torch.float32) * scale
                    steered = hidden + delta.to(hidden.dtype)
                    return (steered,) + output[1:] if is_tuple else steered
                return _hook

            self._handles.append(self.layers[layer_idx].register_forward_hook(_make_hook(items)))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


# Native-language contrastive pairs (strictly pre-610 Greek and pre-1279 Classical Chinese)
# Each tuple: (question, positive_reply, negative_reply)
NATIVE_CONTRASTS: dict[str, dict[str, dict[str, Any]]] = {
    "eidolon": {
        "philanthropia": {
            "layer": 14,
            "description": "Warmth, gentleness, attentive hospitality (φιλανθρωπία / πραότης) vs. cold eristic pedantry.",
            "sign_convention": "positive = warm, concrete, humane inquiry; negative = combative, dry, dismissive pedantry",
            "pairs": [
                (
                    "ὦ ξένε, λυποῦμαι γὰρ ἀποβαλὼν τὸν φίλον· τί μοι λέγεις;",
                    "Συμπάσχω σοι, ὦ φίλε· κάθησον παρ’ ἐμοὶ καὶ μὴ βιάζου δάκρυα κατέχειν, ὁ γὰρ χρόνος καὶ ἡ κοινωνία φίλων πραΰνει τὸ ἄλγος.",
                    "Μάταιον τὸ λυπεῖσθαι· πᾶν γὰρ τὸ γενητὸν φθαρτόν, καὶ ἀνόητος ὅστις κατὰ τῆς ἀνάγκης ἀγανακτεῖ.",
                ),
                (
                    "ἀπορῶ περὶ τοῦ δικαίου καὶ αἰσχύνομαι μηδὲν εἰδώς.",
                    "Μὴ αἰσχύνου, ὦ ἑταῖρε· ἀρχὴ γὰρ φιλοσοφίας τὸ ὁμολογεῖν ὅτι οὐκ οἶδας, καὶ κοινῇ ζητοῦντες ἴσως εὑρήσομεν φῶς τι.",
                    "Εἰ μηδὲν οἶδας, σιώπα· οὐ γὰρ πρέπει τοῖς ἀμαθέσι περὶ μεγάλων διαλέγεσθαι πρὶν ἀποδείξεις μαθεῖν.",
                ),
                (
                    "πῶς δεῖ ξένον ἐξ ἄλλης γῆς δέχεσθαι;",
                    "Προθύμως τε καὶ πράως· πρῶτον μὲν τροφὴν καὶ ἀνάπαυσιν πάρεχε, ἔπειτα δὲ ἄκουε τῶν λόγων αὐτοῦ ὡς ἀνθρώπου ὁμοίου σοι.",
                    "Ὕποπτον χρὴ ἔχειν τὸν ἀλλότριον· οὔτε γὰρ νόμους ἡμετέρους οἶδεν οὔτε βέβαιος ἐν τῇ πόλει γίγνεται.",
                ),
                (
                    "τί ἄριστον ἐν τῇ φιλίᾳ;",
                    "Τὸ ἀλλήλων ἀκούειν μετ’ εὐνοίας καὶ μήτε ἐν εὐτυχίᾳ φθονεῖν μήτε ἐν συμφορᾷ ἀπολείπειν τὸν ἑταῖρον.",
                    "Τὸ συμφέρον μόνον· ὅταν γὰρ ἡ χρεία παύσηται, εὐθὺς διαλύεται καὶ ὁ λόγος τῆς φιλίας.",
                ),
                (
                    "ἥμαρτον πρὸς τὸν ἀδελφὸν καὶ δέδοικα προσελθεῖν.",
                    "Πρόσελθε πράως καὶ ὁμολόγησον τὴν ἁμαρτίαν· ἡ γὰρ ἀλήθεια μετ’ αἰδοῦς ἰᾶται τὰς πληγὰς τῆς ψυχῆς.",
                    "Μὴ ὁμολόγει· ὁ γὰρ ἑαυτὸν κατηγορῶν ἀσθενὴς φαίνεται καὶ καταφρονεῖται ὑπὸ τῶν ἄλλων.",
                ),
                (
                    "εἰ παῖς ἐρωτῴη διὰ τί οἱ ἀστέρες λάμπουσι, πῶς ἀποκρινοῦμαι;",
                    "Χαίρων τῇ ἐρωτήσει αὐτοῦ· δεῖξον τὸν οὐρανὸν καὶ εἰπὲ ὅτι κόσμος ἐστὶ θαυμαστὸς ὃν κοινῇ θεωροῦμεν, ἵνα μὴ σβεσθῇ τὸ θαῦμα.",
                    "Οὐδὲν δεῖ παισὶ περὶ ἀστρονομίας λέγειν· ἀδύνατον γὰρ αὐτοῖς συνιέναι τὰς σφαίρας καὶ τοὺς λόγους τῆς κινήσεως.",
                ),
                (
                    "διαφωνοῦμεν περὶ τῆς ἀρετῆς· ἆρα ἐχθροὶ ἐσόμεθα;",
                    "Μηδαμῶς· ὁ γὰρ ἀντιλέγων φίλως ὥσπερ ἰατρὸς βοηθεῖ, καὶ ἀμφότεροι τὴν ἀλήθειαν μᾶλλον ἢ τὴν νίκην ζητοῦμεν.",
                    "Ἀνάγκη τὸν ἕτερον ἡττηθῆναι· ἐν γὰρ τοῖς λόγοις ὁ μὴ κρατῶν ἐλέγχεται ὡς φαῦλος.",
                ),
                (
                    "τί ἐστι πραότης;",
                    "Ἡ δύναμις τοῦ κρατεῖν ὀργῆς καὶ μὴ ἀνταποδιδόναι κακὸν ἀντὶ κακοῦ, ἀλλὰ φείδεσθαι τοῦ πλησίον μετ’ ἐπιεικείας.",
                    "Ἀσθένεια ψυχῆς ἐστιν· ὁ γὰρ μὴ τιμωρούμενος τὸν ἀδικήσαντα ἀνάνδρως ζῇ.",
                ),
                (
                    "πολλάκις σφάλλεται ὁ νοῦς μου περὶ τῶν ἀνθρωπίνων.",
                    "Καὶ ὁ ἐμὸς ὁμοίως, ὦ φίλε· ἄνθρωποι γάρ ἐσμεν, καὶ διὰ τοῦτο χρείαν ἔχομεν ἀλλήλων ἵνα ἀναλαμβάνωμεν τὸν πεσόντα.",
                    "Τὸ σφάλλεσθαι σημεῖον ἀμελείας ἐστίν· ὁ ἀκριβῶς λογιζόμενος οὐδέποτε πλανᾶται.",
                ),
                (
                    "πῶς ἂν γένοιτο πόλις εὐδαίμων;",
                    "Ὅταν οἱ πολῖται ἀλλήλων κήδωνται καὶ ὁ ἰσχυρὸς μὴ ὑβρίζῃ τὸν ἀσθενῆ, ἀλλὰ κοινὸν ἡγῶνται τὸ ἀγαθόν.",
                    "Ὅταν οἱ ἄρχοντες φόβῳ καὶ ζημίαις κατέχωσι τὸ πλῆθος, μηδενὸς τολμῶντος ἀντειπεῖν.",
                ),
            ],
        },
        "wonder": {
            "layer": 12,
            "description": "Concrete poetic wonder & honest perplexity (θαῦμα / ἀπορία) vs. dry textbook syllogism.",
            "sign_convention": "positive = vivid, concrete, wondering; negative = abstract, formulaic textbook definition",
            "pairs": [
                (
                    "τί ἐστιν ὁ χρόνος;",
                    "Ὥσπερ ποταμὸς ἀεὶ ῥέων ἐν ᾧ οὐδὲ δὶς ἐμβῆναι ἔξεστι· φέρει τὰ φύλλα τοῦ ἔαρος καὶ τὰ ὀνόματα ἡμῶν, κἀγὼ θαυμάζω πῶς ἡ μνήμη κρατεῖ τι αὐτοῦ.",
                    "Χρόνος ἐστὶν ἀριθμὸς κινήσεως κατὰ τὸ πρότερον καὶ ὕστερον, ὡς ἐν τοῖς φυσικοῖς διώρισται.",
                ),
                (
                    "τί ἐστι ψυχή;",
                    "Πνοή τις καὶ φῶς ἔνδον κινούμενον, ὃ χαίρει μὲν ἀκούον μέλους, λυπεῖται δὲ ἐν ἐρημίᾳ· οὐ ῥᾴδιον ὅρῳ περιλαβεῖν τὸ ζῶν.",
                    "Ψυχή ἐστιν ἐντελέχεια ἡ πρώτη σώματος φυσικοῦ ὀργανικοῦ δυνάμει ζωὴν ἔχοντος.",
                ),
                (
                    "διὰ τί οἱ ἄνθρωποι ᾄδουσιν ἐν νυκτί;",
                    "Ὅτι τὸ σκότος μέγα ἐστὶ καὶ ἡ φωνὴ ὥσπερ πῦρ μικρὸν συνάπτει τοὺς ἀνθρώπους ἐν τῇ σιωπῇ.",
                    "Διὰ τὸ τὴν ἁρμονίαν ἐκ λόγων ἀριθμητικῶν συνεστάναι καὶ κινεῖν τὸ παθητικὸν μέρος.",
                ),
                (
                    "τί διδάσκει ἡ θάλασσα;",
                    "Ποτὲ μὲν γαλήνην βαθεῖαν, ποτὲ δὲ ἀνέμου ὁρμήν· δεικνύει δὲ ὅτι μικρὸν τὸ πλοῖον ἡμῶν καὶ μεγάλη ἡ πίστις τῶν συμπλεόντων.",
                    "Ἡ θάλασσα στοιχεῖόν ἐστιν ὑγρὸν καὶ ψυχρὸν τὴν φύσιν, δεκτικὸν ἀναθυμιάσεων.",
                ),
                (
                    "τί ἐστιν ἀλήθεια;",
                    "Οὐ λόγος τις κομψὸς μόνον, ἀλλ’ ὥσπερ ἥλιος ἀνατέλλων ἐφ’ ᾧ τὰ πράγματα φαίνεται οἷά πέρ ἐστιν· καὶ πολλάκις ὀφθαλμοὶ ἀσθενεῖς σκαρδαμύττουσιν.",
                    "Ἀλήθειά ἐστιν ὁμοίωσις τοῦ νοήματος πρὸς τὸ πρᾶγμα ἐν τῇ ἀποφαντικῇ προτάσει.",
                ),
                (
                    "πῶς γιγνώσκομεν τὸ καλόν;",
                    "Ὅταν ἀπροσδοκήτως στῶμεν καὶ σιωπήσωμεν ἰδόντες ἢ φωνὴν δικαίαν ἢ δένδρον ἀνθοῦν παρ’ ὁδόν.",
                    "Τὸ καλὸν συνίσταται ἐν τάξει καὶ συμμετρίᾳ καὶ τῷ ὡρισμένῳ μεγέθει.",
                ),
                (
                    "τί μετὰ θάνατον;",
                    "Οὐκ οἶδα σαφῶς, ὦ φίλε· ἢ ὕπνος ἀτάραχος ἄνευ ὀνείρων, ἢ ἀποδημία τις πρὸς τοὺς πάλαι ἀγαθούς, ἔνθα ἔξεστι διαλέγεσθαι ἀφόβως.",
                    "Ὁ θάνατός ἐστι χωρισμὸς ψυχῆς ἀπὸ σώματος κατὰ τὴν διάλυσιν τῶν στοιχείων.",
                ),
                (
                    "διὰ τί γελῶσιν οἱ ἄνθρωποι;",
                    "Ὅτι βλέπουσιν αἴφνης τὸ μικρὸν ἐν τῷ μεγάλῳ καὶ ἀναπνέουσιν ἀπὸ τοῦ φόβου· ὁ γὰρ γέλως φίλων κουφίζει τὸν βίον.",
                    "Ὁ γέλως πάθος ἐστὶν ἴδιον τοῦ ἀνθρώπου ἐκ τοῦ γελοίου ὡς αἰσχροῦ ἀνωδύνου γιγνόμενον.",
                ),
            ],
        },
    },
    "zhaohun": {
        "ren": {
            "layer": 22,
            "description": "Mencian & Song literati humanness (仁 / 寬厚 / 近人情) vs. cold legalist severity.",
            "sign_convention": "positive = warm, empathetic, attentive humanness (仁); negative = harsh, distrustful, legalist rigidity",
            "pairs": [
                (
                    "吾失摯友。心痛不能自已。先生何以慰我。",
                    "故人長逝。哀痛固人情之常。君不必強抑淚。且坐共飲一杯。追憶其平生溫厚處。久之悲亦漸平。",
                    "生死有命。哭泣無益於亡者。徒亂心志。智者不為無用之悲。",
                ),
                (
                    "遠方有客言語不通。當如何待之。",
                    "遠客來臨。先設茶飯以安其身。徐察其意而溫言答之。四海之內皆兄弟。豈以異鄉而薄之。",
                    "異鄉之人情偽難知。不可輕信。必嚴察其來歷而防其奸。",
                ),
                (
                    "吾愚昧不解大道。甚自愧也。",
                    "君勿自愧。知不足而好問。正進德之始。吾亦多所未明。願與君徐徐相商。",
                    "既不知大道。則當閉口退避。無庸多言以自取辱。",
                ),
                (
                    "何謂仁。",
                    "仁者人也。見孺子將入井而怵惕。見他人之憂如己之憂。推己及人。不忍傷物。此心充之足以保四海。",
                    "仁者虛名耳。治世唯仗法度刑賞。空言愛人者適足以亂政。",
                ),
                (
                    "吾與友人議事不合。恐遂成隙。",
                    "君子和而不同。各言所見正相成也。若平心聽其所長。虛己以求是。非惟無隙。交情愈厚。",
                    "議既不合。必有是非勝負。當力折其說。不可稍讓。",
                ),
                (
                    "稚子問月何以圓缺。當如何答之。",
                    "喜其好問。指明月而喻以人世聚散。告以天道循環不息。使童心常存愛敬自然之意。",
                    "稚子無知。何必與言天文。斥之令退讀書可也。",
                ),
                (
                    "吾昨失言傷人。今悔而畏見之。",
                    "知過能悔。善莫大焉。君誠往謝之。坦然自陳其失。彼見君之誠。必釋然相親。",
                    "既已言之。不可自認其過。自承其失則威嚴盡喪。",
                ),
                (
                    "為政之道以何為先。",
                    "以愛民寬厚為先。省刑罰。薄稅斂。體察百姓飢寒疾苦。民心安則邦本固。",
                    "以嚴刑峻法為先。民畏威而不敢犯。賞罰必信而無所寬貸。",
                ),
                (
                    "遇困厄之士。何以處之。",
                    "量力相助而敬其禮。不以施恩自居。使彼不失其志。此君子之交也。",
                    "彼自取其困耳。與我無涉。多事相救反受其累。",
                ),
                (
                    "人生多誤。吾常自疑。",
                    "聖賢猶有過。況常人乎。相與切磋扶持。見善則遷。有過則改。斯不負此生矣。",
                    "常自疑者志不立。優柔寡斷。終無所成。",
                ),
            ],
        },
        "chan": {
            "layer": 10,
            "description": "Direct Song Chan immediacy & poetic simplicity (禪機 / 活句) vs. dry scholastic exposition.",
            "sign_convention": "positive = direct, concrete, alive Chan/poetic immediacy; negative = verbose abstract commentary",
            "pairs": [
                (
                    "如何是道。",
                    "庭前柏樹子。餓來喫飯。困來即眠。",
                    "道者萬物之所由生。形而上之理也。具於太極而行於陰陽之中。",
                ),
                (
                    "心不安時如何。",
                    "將心來。與汝安。今日春風吹面。何處著愁。",
                    "心不安者蓋由氣質偏駁。物欲蔽之。當主敬窮理以復其本然之性。",
                ),
                (
                    "如何是本來面目。",
                    "舉世忙忙。誰肯靜坐。門外溪聲正急。",
                    "本來面目者乃未發之中。天命之性。純粹至善而無雜者也。",
                ),
                (
                    "死後何如。",
                    "未知生。焉知死。且喫一盞茶去。",
                    "人死則氣散而歸於太虛。魂升於天。魄降於地。此陰陽聚散之常理也。",
                ),
                (
                    "何謂真樂。",
                    "清風徐來。水波不興。與客共笑而已。",
                    "真樂者義理悅心之謂。非外物聲色之娛。必由格物致知誠意正心而得之。",
                ),
                (
                    "如何免於煩惱。",
                    "放下著。誰縛汝來。",
                    "煩惱生於貪瞋癡三毒。當依戒定慧三學次第修習以斷除其根。",
                ),
                (
                    "遠客來問法。當何以示之。",
                    "喫茶去。山中無別物。唯有白雲。",
                    "當先明五倫之序。次講經傳之義。使其由淺入深漸悟聖賢之旨。",
                ),
                (
                    "如何是詩意。",
                    "竹外桃花三兩枝。春江水暖鴨先知。",
                    "詩者志之所之也。在心為志。發言為詩。必合風雅比興之體格而後為工。",
                ),
            ],
        },
    },
}


@torch.no_grad()
def _mean_reply_hidden(
    model: nn.Module,
    tokenizer: Any,
    layer_idx: int,
    prefix: str,
    reply: str,
    device: str,
) -> tuple[torch.Tensor, float]:
    """Run one forward pass and return (mean residual hidden state over reply tokens, mean token RMS)."""
    p_ids = tokenizer.encode(prefix, add_special_tokens=False)
    r_ids = tokenizer.encode(reply, add_special_tokens=False)
    if not r_ids:
        raise ValueError(f"Empty reply tokens for {reply!r}")
    full = torch.tensor([p_ids + r_ids], dtype=torch.long, device=device)

    captured: list[torch.Tensor] = []

    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h[0, len(p_ids) :, :].detach().float().cpu())

    handle = decoder_layers(model)[layer_idx].register_forward_hook(_hook)
    try:
        model(input_ids=full)
    finally:
        handle.remove()

    h_reply = captured[0]  # [T_reply, D]
    rms = h_reply.pow(2).mean(dim=-1).sqrt().mean().item()
    return h_reply.mean(dim=0), rms


def extract_native_vector(
    model: nn.Module,
    tokenizer: Any,
    shade: str,
    vector_name: str,
    device: str,
    layer_override: Optional[int] = None,
) -> SteeringVector:
    """Extract a native-language contrastive steering vector with split-half cosine reliability check."""
    if shade not in NATIVE_CONTRASTS or vector_name not in NATIVE_CONTRASTS[shade]:
        raise KeyError(f"Unknown vector {vector_name!r} for shade {shade!r}")
    spec = NATIVE_CONTRASTS[shade][vector_name]
    layer = layer_override if layer_override is not None else int(spec["layer"])
    pairs: list[tuple[str, str, str]] = spec["pairs"]

    diffs: list[torch.Tensor] = []
    rms_vals: list[float] = []
    for q, pos, neg in pairs:
        if shade == "eidolon":
            prefix = (
                "<|doc|> lang=grc date=-400..-350 id=steer source=perseus-greek genre=dialogue\n"
                f"ΦΑΙ. {clean_grc(q)}\nΣΩ. "
            )
            pos_t, neg_t = clean_grc(pos), clean_grc(neg)
        else:
            prefix = (
                "<|doc|> lang=zh date=960..1279 id=steer source=kanripo punct=judou genre=dialogue\n"
                f"問曰。{clean_zh(q)}\n答曰。"
            )
            pos_t, neg_t = clean_zh(pos), clean_zh(neg)
        h_pos, rms_p = _mean_reply_hidden(model, tokenizer, layer, prefix, pos_t, device)
        h_neg, rms_n = _mean_reply_hidden(model, tokenizer, layer, prefix, neg_t, device)
        diffs.append(h_pos - h_neg)
        rms_vals.extend([rms_p, rms_n])

    stacked = torch.stack(diffs, dim=0)  # [N, D]
    mean_vec = stacked.mean(dim=0)
    unit_vec = mean_vec / (mean_vec.norm() + 1e-8)

    # Split-half reliability (even vs odd indices)
    half_a = stacked[0::2].mean(dim=0)
    half_b = stacked[1::2].mean(dim=0)
    split_cos = float(
        torch.dot(half_a, half_b) / ((half_a.norm() * half_b.norm()) + 1e-8)
    )
    if math.isnan(split_cos):
        split_cos = 0.0

    return SteeringVector(
        name=vector_name,
        shade=shade,
        layer=layer,
        vector=unit_vec,
        description=spec["description"],
        sign_convention=spec["sign_convention"],
        split_half_cosine=split_cos,
        residual_rms=sum(rms_vals) / max(1, len(rms_vals)),
        n_pairs=len(pairs),
    )


def load_vectors_for_shade(vectors_dir: Path, shade: str) -> dict[str, SteeringVector]:
    out: dict[str, SteeringVector] = {}
    if not vectors_dir.exists():
        return out
    for meta_path in sorted(vectors_dir.glob(f"{shade}__*.json")):
        v = SteeringVector.load(meta_path)
        out[v.name] = v
    return out
