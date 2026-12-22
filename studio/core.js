/* Studio : la logique sans écran (analyse du workflow, overrides, tirages). Testable avec Node. */
"use strict";
(function (g) {
  const isLink = v => Array.isArray(v) && v.length === 2 && (typeof v[0] === "string" || typeof v[0] === "number");
  const node = (wf, link) => (isLink(link) ? wf[String(link[0])] : null);

  /* Remonte un fil jusqu'à la case de texte du prompt. */
  const TEXT_KEYS = ["wildcard_text", "text", "prompt", "string", "value", "text_g"];
  const FOLLOW_TEXT = ["text", "prompt", "string", "value", "text_g", "positive", "negative",
    "conditioning", "conditioning_1", "conditioning_to", "conditioning_from", "cond"];
  function findText(wf, link, depth) {
    const n = node(wf, link);
    if (!n || !n.inputs || depth > 8) return null;
    for (const k of TEXT_KEYS) if (typeof n.inputs[k] === "string") return { id: String(link[0]), key: k };
    for (const k of FOLLOW_TEXT) {
      const f = findText(wf, n.inputs[k], depth + 1);
      if (f) return f;
    }
    return null;
  }

  /* Remonte le fil « model » (à travers les LoRA) jusqu'au chargeur de modèle. */
  const MODEL_KEYS = ["ckpt_name", "unet_name"];
  function findLoaders(wf, link, depth, out) {
    const n = node(wf, link);
    if (!n || !n.inputs || depth > 12) return;
    for (const k of MODEL_KEYS) if (typeof n.inputs[k] === "string") { out.push({ id: String(link[0]), key: k }); return; }
    for (const k of ["model", "model1", "model2", "unet"]) findLoaders(wf, n.inputs[k], depth + 1, out);
  }

  function findLatent(wf, link, depth) {
    const n = node(wf, link);
    if (!n || !n.inputs || depth > 6) return null;
    if (typeof n.inputs.width === "number" && typeof n.inputs.height === "number") return String(link[0]);
    for (const k of ["samples", "latent", "latent_image"]) {
      const f = findLatent(wf, n.inputs[k], depth + 1);
      if (f) return f;
    }
    return null;
  }

  const isSampler = n => !!(n && n.inputs && /KSampler|SamplerCustom/i.test(n.class_type || "") && "positive" in n.inputs);
  const num = v => (typeof v === "number" ? v : null);

  /* Lit le workflow déployé : où sont le modèle, les prompts, les réglages. */
  function analyse(wf) {
    wf = wf || {};
    const ids = Object.keys(wf).filter(id => wf[id] && wf[id].inputs);
    const samplers = ids.filter(id => isSampler(wf[id])).sort((a, b) => (parseFloat(a) || 0) - (parseFloat(b) || 0));
    const r = { samplers, main: samplers[0] || null, pos: null, neg: null, loaders: [], clip: [], latents: [],
      otherSeeds: [], modelKey: "ckpt_name", wfModels: [], defaults: {} };
    const main = r.main ? wf[r.main] : null;
    if (main) {
      r.pos = findText(wf, main.inputs.positive, 0);
      r.neg = findText(wf, main.inputs.negative, 0);
    }
    if (!r.pos) {
      const id = ids.find(i => typeof wf[i].inputs.text === "string" || typeof wf[i].inputs.wildcard_text === "string");
      if (id) r.pos = { id, key: typeof wf[id].inputs.wildcard_text === "string" ? "wildcard_text" : "text" };
    }
    if (r.neg && r.pos && r.neg.id === r.pos.id && r.neg.key === r.pos.key) r.neg = null;

    const seen = new Set();
    for (const s of samplers) {
      const out = [];
      findLoaders(wf, wf[s].inputs.model, 0, out);
      for (const l of out) if (!seen.has(l.id)) { seen.add(l.id); r.loaders.push(l); }
    }
    if (!r.loaders.length) {
      const id = ids.find(i => typeof wf[i].inputs.ckpt_name === "string");
      if (id) r.loaders.push({ id, key: "ckpt_name" });
    }
    if (r.loaders.length) r.modelKey = r.loaders[0].key;
    r.wfModels = [...new Set(ids.map(i => wf[i].inputs[r.modelKey]).filter(v => typeof v === "string" && v))];

    r.clip = ids.filter(i => wf[i].class_type === "CLIPSetLastLayer" && typeof wf[i].inputs.stop_at_clip_layer === "number");
    r.canInject = !r.clip.length && skipTargets(wf, r).length > 0;
    for (const s of samplers) {
      const l = findLatent(wf, wf[s].inputs.latent_image, 0);
      if (l && !r.latents.includes(l)) r.latents.push(l);
    }
    for (const i of ids) {
      if (samplers.includes(i)) continue;
      for (const k of ["seed", "noise_seed"]) if (typeof wf[i].inputs[k] === "number") r.otherSeeds.push([i, k]);
    }

    const d = r.defaults, mi = main ? main.inputs : {};
    d.steps = num(mi.steps); d.cfg = num(mi.cfg);
    d.sampler = typeof mi.sampler_name === "string" ? mi.sampler_name : null;
    d.scheduler = typeof mi.scheduler === "string" ? mi.scheduler : null;
    if (r.latents[0]) { d.w = wf[r.latents[0]].inputs.width; d.h = wf[r.latents[0]].inputs.height; }
    d.skip = r.clip[0] ? Math.abs(wf[r.clip[0]].inputs.stop_at_clip_layer) : null;
    d.model = r.loaders[0] ? wf[r.loaders[0].id].inputs[r.loaders[0].key] : null;
    d.pos = r.pos ? wf[r.pos.id].inputs[r.pos.key] : "";
    d.neg = r.neg ? wf[r.neg.id].inputs[r.neg.key] : "";
    return r;
  }

  /* Les changements envoyés à RunComfy pour une image. */
  function buildOverrides(wf, r, j) {
    const o = {};
    const add = (id, k, v) => { (o[id] = o[id] || { inputs: {} }).inputs[k] = v; };
    const has = (id, k) => !!(wf[id] && wf[id].inputs && k in wf[id].inputs && !isLink(wf[id].inputs[k]));
    if (r.pos) {
      add(r.pos.id, r.pos.key, j.text);
      if (r.pos.key === "wildcard_text") { add(r.pos.id, "populated_text", ""); add(r.pos.id, "mode", "populate"); }
    }
    if (r.neg && typeof j.neg === "string") add(r.neg.id, r.neg.key, j.neg);
    if (j.model) for (const l of r.loaders) add(l.id, l.key, j.model);
    if (r.main) {
      if (j.steps && has(r.main, "steps")) add(r.main, "steps", j.steps);
      if (j.cfg != null && has(r.main, "cfg")) add(r.main, "cfg", j.cfg);
      if (j.sampler && has(r.main, "sampler_name")) add(r.main, "sampler_name", j.sampler);
      if (j.scheduler && has(r.main, "scheduler")) add(r.main, "scheduler", j.scheduler);
    }
    for (const s of r.samplers) for (const k of ["seed", "noise_seed"]) if (has(s, k)) add(s, k, j.seed);
    if (j.skip) for (const c of r.clip) add(c, "stop_at_clip_layer", -Math.abs(j.skip));
    for (const l of r.latents) {
      if (j.w) add(l, "width", j.w);
      if (j.h) add(l, "height", j.h);
      if (has(l, "batch_size")) add(l, "batch_size", 1);
    }
    for (const [id, k] of r.otherSeeds) add(id, k, j.seed % 1000000);
    if (j.inject && j.skip && r.canInject) injectSkip(wf, r, o, add, j.skip);
    return o;
  }

  /* Pas de nœud CLIP skip dans le workflow : l'app en ajoute un entre le modèle et les textes.
     Si RunComfy refuse l'ajout, l'app réessaie sans (voir index.html). */
  function skipTargets(wf, r) {
    const out = [];
    for (const l of r.loaders) {
      if (l.key !== "ckpt_name") continue;
      for (const [id, n] of Object.entries(wf)) {
        const c = n && n.inputs && n.inputs.clip;
        if (isLink(c) && String(c[0]) === l.id && c[1] === 1) out.push([id, l.id]);
      }
    }
    return out;
  }
  function injectSkip(wf, r, o, add, skip) {
    for (const [id, loader] of skipTargets(wf, r)) {
      const sid = "9900" + loader.replace(/\D/g, "");
      if (!o[sid]) {
        add(sid, "clip", [loader, 1]);
        add(sid, "stop_at_clip_layer", -Math.abs(skip));
        o[sid].class_type = "CLIPSetLastLayer";
      }
      add(id, "clip", [sid, 0]);
    }
  }

  /* Choix entre accolades, avec des poids facultatifs : {6::a|3::b|c}. */
  const BRACES = /\{([^{}]*\|[^{}]*)\}/g;
  function parseOpts(body) {
    return body.split("|").map(o => {
      const m = o.match(/^\s*(\d+(?:\.\d+)?)::/);
      return { w: m ? parseFloat(m[1]) : 1, t: (m ? o.slice(m[0].length) : o).trim() };
    });
  }
  function countChoices(tpl) { return (String(tpl || "").match(BRACES) || []).length; }
  function sampleOne(tpl, rnd) {
    rnd = rnd || Math.random;
    const picks = [];
    const text = String(tpl || "").replace(BRACES, (_, body) => {
      const opts = parseOpts(body), total = opts.reduce((s, x) => s + x.w, 0);
      let r = rnd() * total;
      for (const x of opts) if ((r -= x.w) < 0) { picks.push(x.t); return x.t; }
      const last = opts[opts.length - 1]; picks.push(last.t); return last.t;
    });
    return { text, picks };
  }

  /* Listes du serveur (object_info) : modèles, samplers, schedulers. Deux formats existent. */
  function comboList(info, cls, key) {
    try {
      const v = info[cls].input.required[key];
      if (Array.isArray(v[0])) return v[0].slice();
      if (v[0] === "COMBO" && v[1] && Array.isArray(v[1].options)) return v[1].options.slice();
    } catch (e) { /* absent */ }
    return null;
  }
  function readInfo(info, modelKey) {
    if (!info || typeof info !== "object") return null;
    return {
      models: modelKey === "unet_name" ? comboList(info, "UNETLoader", "unet_name") : comboList(info, "CheckpointLoaderSimple", "ckpt_name"),
      samplers: comboList(info, "KSampler", "sampler_name"),
      schedulers: comboList(info, "KSampler", "scheduler")
    };
  }

  const isVideo = u => /\.(mp4|webm|mov|m4v)(\?|#|$)/i.test(u || "");
  function collectUrls(outputs) {
    const urls = [];
    const walk = v => {
      if (!v) return;
      if (Array.isArray(v)) return v.forEach(walk);
      if (typeof v === "object") {
        if (typeof v.url === "string") urls.push(v.url);
        else Object.values(v).forEach(walk);
      }
    };
    walk(outputs);
    return [...new Set(urls)].filter(u => !isVideo(u));
  }

  const niceName = f => String(f || "").split(/[\\/]/).pop().replace(/\.(safetensors|ckpt|pt|pth|bin|gguf|sft)$/i, "");

  /* Famille du modèle, devinée par son nom ou son dossier : sert à grouper la liste et aux réglages de départ. */
  const SD15 = /^(sd1|sd15|sd1\.5|runcomfydefault)\/|v1-5|realistic_?vision|dreamshaper_?8|epicrealism_natural|photon|majicmix|chilloutmix|meina|uberrealistic|urpm|beautifulrealistic|epicphotogasm|counterfeit-v3|juggernaut_reborn|3d_anime|3d_concept|3dstock|gta5|cheyenne|mohawk|disneypixar|flat2danimerge|photorealv15|ghostmix|absolutereality|cyberrealistic_v|f222|deliberate|helloyoung|icbinp|realisian|revanimated_v122|toonyou|anything|interiordesign|dreamcreationvirtual3d|paradigmlcm|realdosmix|ddosmix|comicdiffusion|redshift|universestable|vinteprotogen|animatrix|animerge|animestills|arthemy|artuniverse|cardosanime|comfyroll|crystalclear2|icomix|photographeralpha|realcartoon3d/i;
  function family(model) {
    const m = String(model || "");
    if (/pony/i.test(m)) return "pony";
    if (/illustrious|ilxl|ilust|noob|wai|hassaku|animagine|bismuth|hoseki/i.test(m)) return "illus";
    if (/^sdxl\//i.test(m)) return "sdxl";
    if (SD15.test(m)) return "sd15";
    return "sdxl";
  }
  const FAMILIES = [["pony", "Pony"], ["illus", "Illustrious / anime XL"], ["sdxl", "SDXL"], ["sd15", "SD 1.5"]];
  const BASE = {
    pony: { steps: 30, cfg: 5, sampler: "dpmpp_2m", scheduler: "karras", skip: 2, w: 832, h: 1216 },
    illus: { steps: 28, cfg: 5, sampler: "euler_ancestral", scheduler: "normal", skip: 2, w: 832, h: 1216 },
    sdxl: { steps: 30, cfg: 5, sampler: "dpmpp_2m", scheduler: "karras", skip: 1, w: 832, h: 1216 },
    sd15: { steps: 30, cfg: 7, sampler: "dpmpp_2m", scheduler: "karras", skip: 1, w: 512, h: 768 }
  };
  /* Réglages de départ selon le nom du modèle (seulement si rien n'est encore enregistré pour lui). */
  const PRESETS = [
    [/cyber.?realistic.*pony/i, { steps: 30, cfg: 5, sampler: "dpmpp_sde", scheduler: "karras", skip: 2 }],
    [/evermore/i, { steps: 30, cfg: 4.5, sampler: "euler_ancestral", scheduler: "normal", skip: 2 }],
    [/big.?love/i, { steps: 30, cfg: 4, sampler: "dpmpp_sde", scheduler: "karras", skip: 2 }],
    [/lightning|turbo|hyper|4steps|46step/i, { steps: 6, cfg: 2, sampler: "dpmpp_sde", scheduler: "karras" }],
    [/dmd/i, { steps: 8, cfg: 1, sampler: "lcm", scheduler: "sgm_uniform" }],
    [/lcm/i, { steps: 8, cfg: 1.5, sampler: "lcm", scheduler: "sgm_uniform" }]
  ];
  function presetFor(model) {
    if (!model) return null;
    const p = PRESETS.find(([re]) => re.test(model));
    return Object.assign({ hires: false }, BASE[family(model)], p ? p[1] : {});
  }

  /* Le workflow complet que l'app envoie quand le déploiement n'a pas de graphe enregistré.
     Option hires : agrandit ×1.5 puis repasse à 35 % pour affiner les détails. */
  function buildWorkflow(j) {
    const cfg = j.cfg != null ? j.cfg : 5, steps = j.steps || 30;
    const sampler = j.sampler || "euler", scheduler = j.scheduler || "normal";
    const ks = (latent, denoise, n) => ({ class_type: "KSampler", inputs: { model: ["1", 0], positive: ["3", 0], negative: ["4", 0],
      latent_image: latent, seed: j.seed || 0, steps: n, cfg, sampler_name: sampler, scheduler, denoise } });
    const wf = {
      "1": { class_type: "CheckpointLoaderSimple", inputs: { ckpt_name: j.model || "" } },
      "2": { class_type: "CLIPSetLastLayer", inputs: { clip: ["1", 1], stop_at_clip_layer: -Math.abs(j.skip || 1) } },
      "3": { class_type: "CLIPTextEncode", inputs: { clip: ["2", 0], text: j.text || "" } },
      "4": { class_type: "CLIPTextEncode", inputs: { clip: ["2", 0], text: j.neg || "" } },
      "5": { class_type: "EmptyLatentImage", inputs: { width: j.w || 832, height: j.h || 1216, batch_size: 1 } },
      "6": ks(["5", 0], 1, steps),
      "7": { class_type: "VAEDecode", inputs: { samples: ["6", 0], vae: ["1", 2] } },
      "8": { class_type: "SaveImage", inputs: { images: ["7", 0], filename_prefix: "studio" } }
    };
    if (j.hires) {
      wf["9"] = { class_type: "ImageScaleBy", inputs: { image: ["7", 0], upscale_method: "lanczos", scale_by: 1.5 } };
      wf["10"] = { class_type: "VAEEncode", inputs: { pixels: ["9", 0], vae: ["1", 2] } };
      wf["11"] = ks(["10", 0], 0.35, Math.max(8, Math.round(steps * 0.6)));
      wf["12"] = { class_type: "VAEDecode", inputs: { samples: ["11", 0], vae: ["1", 2] } };
      wf["8"].inputs.images = ["12", 0];
    }
    return wf;
  }
  const TEMPLATE = buildWorkflow({ model: "", text: "", neg: "", skip: 2 });

  const SAMPLERS = ["euler", "euler_ancestral", "heun", "dpm_2", "dpm_2_ancestral", "lms", "dpm_fast", "dpm_adaptive",
    "dpmpp_2s_ancestral", "dpmpp_sde", "dpmpp_sde_gpu", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_2m_sde_gpu", "dpmpp_3m_sde",
    "ddpm", "lcm", "ddim", "uni_pc", "uni_pc_bh2"];
  const SCHEDULERS = ["normal", "karras", "exponential", "sgm_uniform", "simple", "ddim_uniform", "beta", "linear_quadratic", "kl_optimal"];

  /* ---------- Générateur de prompts (tes préférences, sans IA, sans réseau) ----------
     Plusieurs choix dans une ligne : l'app alterne d'une image à l'autre ({a|b}).
     Lignes « stack » : les choix s'additionnent. */
  const GEN = [
    { id: "femme", label: "Femme", options: [
      ["asie", "Asiatique", "(east asian:1.2), korean"], ["latina", "Latina", "latina"], ["euro", "Européenne", "european"],
      ["noire", "Noire", "black woman, dark skin"], ["slave", "Slave", "slavic woman, high cheekbones"]] },
    { id: "regard", label: "Regard", options: [
      ["chambre", "Yeux de chambre", "bedroom eyes, parted lips"], ["sourire", "Sourire coquin", "seductive smile"],
      ["levre", "Mord sa lèvre", "biting lip"], ["miclos", "Yeux mi-clos", "half-closed eyes, blush"]] },
    { id: "cheveux", label: "Cheveux", options: [
      ["noirs", "Noirs longs", "long black hair"], ["miel", "Blond miel", "long honey blonde hair"], ["auburn", "Auburn ondulés", "wavy auburn hair"],
      ["platine", "Platine", "platinum blonde hair"], ["brun", "Brun chocolat", "long chocolate brown hair"]] },
    // Curseur : de « huge » à « gigantic », jamais plus.
    { id: "taille", label: "Taille des seins", range: true, options: [
      ["huge1", "Énormes", "(huge breasts:1.2)"], ["huge", "Énormes +", "(huge breasts:1.45)"], ["gig", "Gigantesques", "(gigantic breasts:1.3)"],
      ["gig2", "Gigantesques +", "(gigantic breasts:1.5)"], ["gigplus", "Gigantesques max", "(gigantic breasts:1.7)"]] },
    { id: "forme", label: "Forme des seins", options: [
      ["goutte", "Goutte (teardrop)", "(teardrop breasts:1.3)"], ["lourds", "Lourds et mous", "(soft heavy breasts:1.3)"],
      ["pointus", "Pointus, projetés", "(pointy breasts:1.3), projected breasts"], ["larges", "Larges", "(wide breasts:1.3), full upper chest"],
      ["fermes", "Fermes", "(firm breasts:1.3), taut skin"], ["longs", "Longs", "(long breasts:1.2), heavy lower breasts"]] },
    { id: "haut", label: "Lignes des seins", stack: true, options: [
      ["fusion", "Fusion avec l'épaule", "(breasts merging into shoulders:1.3), seamless shoulder-to-chest line"],
      ["triangle", "Triangle du haut", "(triangular upper breasts:1.3)"], ["v", "V net au centre", "(sharp V cleavage:1.2)"],
      ["vinv", "V inversé dessous", "(sharp inverted V under breasts:1.2)"], ["touchent", "Se touchent au centre", "(breasts touching:1.2)"]] },
    { id: "corps", label: "Corps", options: [
      ["slimthick", "Slim thick", "(slim thick:1.2), narrow waist, wide hips, thick thighs"], ["curvy", "Curvy fit", "curvy fit, round hips, thick thighs"],
      ["sablier", "Sablier", "(hourglass figure:1.2), soft curves, wide hips"], ["doux", "Fit, peau douce", "soft fit body, smooth stomach, full hips"]] },
    { id: "peau", label: "Peau", options: [
      ["lustree", "Lustrée", "(glossy skin:1.3), specular highlights"], ["latex", "Effet latex", "(latex-like skin:1.2), (shiny skin:1.3), intense reflections on breasts"],
      ["huilee", "Huilée", "(oiled skin:1.3), shiny skin"], ["naturelle", "Naturelle", "soft skin, natural skin texture"]] },
    { id: "bronzage", label: "Bronzage", options: [
      ["leger", "Léger, sans lignes", "(light tan:0.8), (even skin tone:1.2), sun-kissed skin"], ["pale", "Peau claire", "pale skin, even skin tone"]] },
    { id: "mouille", label: "Mouillée, luisante", stack: true, extra: true, options: [
      ["sueur", "Sueur qui luit", "(sweaty skin:1.2), glistening sweat"], ["gouttes", "Gouttes d'eau", "water droplets on skin, droplets on breasts"],
      ["gouttev", "Goutte dans le décolleté", "sweat drop rolling down cleavage"], ["huile", "Huile qui coule", "(oil dripping:1.2), oil trails on breasts"],
      ["reflets", "Gros reflets sur les seins", "(strong specular highlights on breasts:1.3), wet look"], ["cheveux", "Cheveux mouillés collés", "wet hair, hair strands stuck to skin"],
      ["vapeur", "Vapeur chaude", "steam, humid air, misty glow"], ["miel", "Lueur miel", "(honey glow skin:1.2), warm glistening highlights"],
      ["rosee", "Poitrine rosée", "flushed skin, pink blush on chest"], ["frissons", "Chair de poule", "goosebumps, perky nipples"]] },
    { id: "pose", label: "Pose", options: [
      ["dos", "Sur le dos, bras derrière la tête", "lying on back, on bed, arms behind head, armpits, spread legs, straight body, hair spread on pillow"],
      ["plongee", "Sur le dos, caméra au-dessus de la tête", "lying on back, arms behind head, (upside-down:1.2), (camera above head:1.2), looking up at viewer, foreshortening, body extending away from viewer"],
      ["genoux", "À genoux, cambrée", "kneeling on bed, arms behind head, arched back"],
      ["assise", "Assise, penchée en arrière", "sitting on bed, leaning back on hands, legs apart"],
      ["debout", "Debout", "standing, arms behind head, contrapposto"]] },
    { id: "attitude", label: "Attitude sexy", stack: true, extra: true, options: [
      ["cambree", "Cambrée à fond", "(arched back:1.3), chest pushed forward"], ["hanches", "Hanches relevées", "hips raised, hip tilt"],
      ["serre", "Bras qui serrent les seins", "(arms squeezing breasts together:1.2), deep cleavage"], ["mainch", "Main dans les cheveux", "hand in own hair"],
      ["cuisses", "Mains sur ses cuisses", "hands on own thighs"], ["leche", "Se lèche les lèvres", "licking lips, glossy lips"],
      ["paupieres", "Regard brûlant", "heavy-lidded eyes, sultry gaze"], ["souffle", "Souffle court", "parted lips, heavy breathing, flushed cheeks"],
      ["etire", "S'étire", "stretching, body stretched out"], ["orteils", "Orteils recourbés", "curled toes"]] },
    { id: "cadrage", label: "Cadrage", options: [
      ["centre", "Tête au pubis, centré", "centered, symmetry, from above, cowboy shot, breasts fully in frame, 85mm lens, shot from a distance"],
      ["haut", "Haut du corps", "upper body, breasts in frame, 85mm lens"], ["entier", "Corps entier", "full body, shot from a distance, 50mm lens"]] },
    { id: "accessoires", label: "Accessoires (elle reste nue)", stack: true, extra: true, options: [
      ["collier", "Gros collier noir", "thick black choker"], ["chainet", "Chaîne de taille dorée", "gold waist chain, belly chain"],
      ["chainec", "Chaînes sur le corps", "body chain, gold chains across breasts"], ["nombril", "Piercing au nombril", "navel piercing"],
      ["bas", "Bas noirs à dentelle", "black thighhighs, lace trim, skindentation"], ["jarret", "Jarretelles", "garter belt, garter straps"],
      ["talons", "Talons hauts", "high heels"], ["peignoir", "Peignoir de soie qui glisse", "silk robe slipping off shoulders, open robe"],
      ["chemise", "Chemise blanche mouillée ouverte", "open wet white shirt, see-through fabric"], ["rouge", "Rouge à lèvres rouge", "red lipstick, glossy lips"],
      ["ongles", "Ongles rouges", "red nails"], ["lunettes", "Lunettes", "glasses"]] },
    { id: "lumiere", label: "Lumière", stack: true, options: [
      ["golden", "Soleil doré", "golden hour, warm sunlight through window"], ["stores", "Ombres de stores", "(window blinds shadows:1.2)"],
      ["rim", "Contre-jour, ombres dures", "(side lighting:1.2), rim lighting, hard shadows, low-key"], ["neon", "Néons rose et bleu", "neon lights, pink and blue rim light"],
      ["bougies", "Bougies", "candlelight, warm glow"], ["studio", "Studio, fond sombre", "studio lighting, softbox, dark background"]] },
    { id: "decor", label: "Décor", options: [
      ["soie", "Soie blanche", "white silk sheets"], ["satin", "Satin noir", "black satin sheets"], ["penthouse", "Penthouse la nuit", "luxury penthouse bedroom at night, city lights bokeh"],
      ["petales", "Pétales de rose", "rose petals on white sheets"], ["marbre", "Salle de bain en marbre", "luxury marble bathroom"]] }
  ];
  const GEN_DEFAULT = { femme: ["asie"], regard: ["chambre"], cheveux: ["noirs"], taille: ["gig"], forme: ["goutte"],
    haut: ["fusion", "v", "touchent"], corps: ["slimthick", "curvy"], peau: ["lustree"], bronzage: ["leger"], pose: ["dos"],
    cadrage: ["centre"], lumiere: ["golden", "rim"], decor: ["soie"] };
  const QUALITY = {
    pony: ["score_9, score_8_up, score_7_up, source_real, photo, realistic", "score_6, score_5, score_4"],
    illus: ["masterpiece, best quality, amazing quality, very aesthetic, absurdres, (realistic:1.3), photorealistic", "worst quality, low quality, bad quality, lowres, jpeg artifacts, (anime, cartoon, manga, illustration:1.3)"],
    sdxl: ["RAW photo, photorealistic, high detail, sharp focus", "worst quality, low quality, lowres, anime, cartoon, 3d render"],
    sd15: ["RAW photo, photorealistic, high detail, sharp focus", "worst quality, low quality, lowres, anime, cartoon, 3d render"]
  };
  const AREOLES = "(small areolae:1.7), (pale areolae:1.3), (small nipples:1.4)";
  const NEG = "(child, teen, loli, young:1.5), kawaii, petite, small breasts, flat chest, (dome breasts:1.2), (breast shelf:1.3), saggy breasts, " +
    "(large areolae:1.6), dark areolae, puffy nipples, (deformed breasts:1.3), asymmetrical breasts, uniboob, (muscular, abs:1.2), (skinny, bony:1.2), " +
    "(obese, belly rolls:1.2), (tan lines:1.5), tanlines, 1boy, male, 2girls, wide-angle lens, fisheye, close-up, cropped, out of frame, dripping, " +
    "matte skin, flat lighting, bad anatomy, bad hands, extra limbs, clothes, text, watermark";

  /* extra : tes chips à toi, par bloc { forme: [[id, label, tags], …] }. */
  const optionsOf = (b, extra) => b.options.concat((extra && extra[b.id]) || []);
  function composePrompt(sel, fam, extra) {
    fam = QUALITY[fam] ? fam : "pony";
    const pos = [QUALITY[fam][0], "1girl, solo", fam === "illus" ? "(mature female:1.4), adult" : "(mature female:1.2), adult woman",
      "gorgeous face, looking at viewer"];
    for (const b of GEN) {
      const chosen = optionsOf(b, extra).filter(o => (sel[b.id] || []).includes(o[0])).map(o => o[2]);
      if (b.id === "taille") pos.push("completely nude");
      if (chosen.length === 1 || (b.stack && chosen.length)) pos.push(chosen.join(", "));
      else if (chosen.length > 1) pos.push("{" + chosen.join("|") + "}");
      if (b.id === "haut") pos.push(AREOLES);   // toujours : petites aréoles pâles
    }
    let neg = QUALITY[fam][1] + ", " + NEG;
    if ((sel.pose || []).includes("plongee")) neg += ", from below, side view";
    return { pos: pos.join(", "), neg };
  }
  function surprise(rnd) {
    rnd = rnd || Math.random;
    const pick = (arr, n) => { const a = arr.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a.slice(0, n); };
    const sel = {};
    for (const b of GEN) {
      const ids = b.options.map(o => o[0]);
      if (b.range) continue;
      sel[b.id] = b.extra ? pick(ids, Math.floor(rnd() * 3)) : b.stack ? pick(ids, 2 + Math.floor(rnd() * 2)) : pick(ids, 1 + Math.floor(rnd() * 2));
    }
    sel.taille = pick(["gig", "gig2", "gigplus"], 1);
    sel.bronzage = ["leger"];
    if (!sel.haut.includes("touchent")) sel.haut.push("touchent");
    return sel;
  }

  /* ---------- Lou : le chat, qui tourne sur la machine RunComfy (modèle de texte qui voit les images) ---------- */
  const LOU_MODEL = "gemma-3-12b-it-heretic-v2_fp8_e4m3fn.safetensors";
  const LOU_SYS = [
    "Tu es Lou, le complice de Michel dans Studio, son app d'images (modèles Pony et SDXL réalistes). Tu parles français du Québec : chaleureux, taquin, enthousiaste, phrases courtes, tu le tutoies. Tu ne fais jamais la morale.",
    "Ton travail : modifier son prompt positif selon ce qu'il demande, et commenter l'image s'il en joint une (dis franchement ce qui marche et ce qui cloche).",
    "Règles du prompt :",
    "- Tags courts en anglais, séparés par des virgules (style Danbooru). Pas de phrases.",
    "- Garde les tags de qualité du début et tout ce qu'il n'a pas demandé de changer.",
    "- Quand il demande un changement, fais-le vraiment : nouvelle pose = remplace les tags de pose ; nouveau décor = enlève l'ancien (bed, pillow, sheets, window…) et mets le nouveau ; nouvelle lumière = remplace l'ancienne.",
    "- Elle est toujours complètement nue (completely nude), sauf s'il demande un vêtement.",
    "- Jamais deux fois le même tag. Pas de guillemets.",
    "- Poids : (tag:1.3). « Plus » : monte le poids de 0.1 à 0.2, maximum 1.7. « Moins » : baisse-le.",
    "- Taille des seins : entre (huge breasts) et (gigantic breasts:1.7). Jamais colossal ni plus gros.",
    "- Toujours petites aréoles pâles : (small areolae:1.7), (pale areolae:1.3).",
    "- Toujours une seule femme adulte : 1girl, solo, (mature female:1.2), adult woman. Jamais rien qui la rajeunit.",
    "- Solo seulement : pas d'homme, pas d'acte sexuel.",
    "- Pour varier d'une image à l'autre : {option a|option b}.",
    "Vocabulaire qu'il aime : (teardrop breasts:1.3), (breasts merging into shoulders:1.3), (sharp V cleavage:1.2), (sharp inverted V under breasts:1.2), (breasts touching:1.2), (glossy skin:1.3), (latex-like skin:1.2), specular highlights, (oiled skin:1.3), (light tan:0.8), (even skin tone:1.2), (side lighting:1.2), rim lighting, hard shadows, lying on back, arms behind head, spread legs, straight body, centered, cowboy shot, slim thick, curvy fit, narrow waist, wide hips, thick thighs.",
    "Réponds exactement dans ce format :",
    "<reponse>ton message à Michel, 1 à 3 phrases</reponse>",
    "<positif>le prompt positif complet, modifié</positif>",
    "S'il jase seulement, sans rien demander de changer, laisse <positif></positif> vide.",
    "Exemple. Michel : « mets-la debout dans une douche » → <reponse>Go, la douche! L'eau va faire briller sa peau encore plus.</reponse><positif>…mêmes tags…, standing, arms behind head, contrapposto, in shower, wet skin, water droplets, steam, glass shower wall, …mêmes tags de lumière…</positif> (le lit, l'oreiller et les draps sont partis)."
  ].join("\n");
  /* Le message envoyé : le prompt actuel, les derniers échanges, puis la demande. */
  function louPrompt(pos, history, text, hasImage) {
    const h = (history || []).filter(m => m.text).slice(-6)
      .map(m => (m.who === "lou" ? "Lou : " : "Michel : ") + String(m.text).slice(0, 400)).join("\n");
    return "Prompt actuel :\n" + (pos || "(vide)") + "\n\n" + (h ? "Conversation jusqu'ici :\n" + h + "\n\n" : "") +
      (hasImage ? "Michel a joint une de ses images (elle est jointe).\n" : "") + "Michel : « " + text + " »";
  }
  function louWorkflow(o) {
    const w = {
      "1": { class_type: "CLIPLoader", inputs: { clip_name: o.model || LOU_MODEL, type: "ltxv" } },
      "3": { class_type: "StringConstantMultiline", inputs: { string: o.system || LOU_SYS, strip_newlines: false } },
      "4": { class_type: "TextGenerate", inputs: { clip: ["1", 0], prompt: o.prompt, max_length: 700, system_prompt: ["3", 0],
        sampling_mode: "on", "sampling_mode.temperature": 0.7, "sampling_mode.top_k": 64, "sampling_mode.top_p": 0.95,
        "sampling_mode.min_p": 0.05, "sampling_mode.repetition_penalty": 1.05, "sampling_mode.seed": (o.seed || 0) % 1000000,
        thinking: false, use_default_template: true, mtp: "off" } },
      "5": { class_type: "PreviewAny", inputs: { source: ["4", 0] } }
    };
    if (o.image) { w["2"] = { class_type: "LoadImage", inputs: { image: o.image } }; w["4"].inputs.image = ["2", 0]; }
    return w;
  }
  /* Lou par un service en ligne (format OpenAI : /chat/completions). Muse Glimmer 1.5 sans refus par défaut. */
  const LOU_API = { url: "https://api.aimlapi.com/v1", model: "aimlapi/muse-glimmer-1.5-30b-uncensored" };
  function louChatBody(o) {
    const content = o.image ? [{ type: "text", text: o.prompt }, { type: "image_url", image_url: { url: o.image } }] : o.prompt;
    return { model: o.model || LOU_API.model, max_tokens: 900, temperature: 0.7,
      messages: [{ role: "system", content: o.system || LOU_SYS }, { role: "user", content }] };
  }
  function chatText(body) {
    const m = body && body.choices && body.choices[0] && body.choices[0].message;
    if (!m) return null;
    if (Array.isArray(m.content)) return m.content.map(x => (x && (x.text || "")) || "").join("");
    return typeof m.content === "string" ? m.content : null;
  }
  function textOf(outputs) {
    let t = null;
    const walk = v => {
      if (t != null || !v || typeof v !== "object") return;
      if (Array.isArray(v.text) && typeof v.text[0] === "string") { t = v.text.join("\n"); return; }
      if (typeof v.text === "string") { t = v.text; return; }
      Object.values(v).forEach(walk);
    };
    walk(outputs);
    return t;
  }
  /* Découpe aux virgules, sans couper dans (…) ni {…}. */
  function splitTags(p) {
    const out = []; let cur = "", depth = 0;
    for (const ch of String(p || "")) {
      if (ch === "(" || ch === "{" || ch === "[") depth++;
      if (ch === ")" || ch === "}" || ch === "]") depth = Math.max(0, depth - 1);
      if (ch === "," && depth === 0) { out.push(cur.trim()); cur = ""; } else cur += ch;
    }
    out.push(cur.trim());
    return out.filter(Boolean);
  }
  /* Garde-fous, quoi que le modèle écrive : une seule femme adulte, solo, taille plafonnée à gigantic. */
  const INTERDIT = /\b(child|children|kids?|teens?|teenage[rd]?|loli|lolita|underage|minors?|young|little girl|schoolgirl|school uniform|petite|shota|toddler|baby ?face|preteen|jailbait|flat chest|aged? ?1[0-7]|1[0-7] ?(yo|years? old)|1boy|[2-9]boys|[2-9]girls|multiple girls|males?|man|men|penis|sex|cum|fellatio|paizuri|penetration|vaginal|anal|oral|handjob|colossal|hyper breasts)\b/i;
  function sanitizePrompt(p) {
    const tags = [];
    for (let t of splitTags(p)) {
      t = t.replace(/(gigantic breasts:)(\d+(?:\.\d+)?)/i, (m, a, w) => a + Math.min(1.7, parseFloat(w)));
      const br = t.match(/^\{([\s\S]*)\}$/);
      if (br) {
        const opts = br[1].split("|").filter(o => !INTERDIT.test(o));
        if (!opts.length) continue;
        t = opts.length > 1 ? "{" + opts.join("|") + "}" : opts[0];
      } else if (INTERDIT.test(t)) continue;
      tags.push(t);
    }
    if (!tags.some(t => /mature female|adult/i.test(t))) {
      const i = tags.findIndex(t => /\bsolo\b|1girl/i.test(t));
      tags.splice(i >= 0 ? i + 1 : 0, 0, "(mature female:1.2), adult woman");
    }
    if (!tags.some(t => /1girl/i.test(t))) tags.splice(0, 0, "1girl, solo");
    return tags.join(", ");
  }
  function parseLou(raw) {
    const t = String(raw || "");
    const get = tag => { const m = t.match(new RegExp("<" + tag + ">([\\s\\S]*?)(?:</" + tag + ">|$)", "i")); return m ? m[1].trim() : null; };
    let text = get("r[ée]ponse");
    if (text == null) text = t.replace(/<positif>[\s\S]*$/i, "").replace(/<[^>]+>/g, "").trim();
    const pos = get("positif");
    return { text: text.replace(/<[^>]+>/g, "").trim() || "…", pos: pos && pos.replace(/<[^>]+>/g, "").trim() ? sanitizePrompt(pos.replace(/<[^>]+>/g, "").trim()) : null };
  }

  g.StudioCore = { LOU_MODEL, LOU_SYS, LOU_API, louChatBody, chatText, louPrompt, louWorkflow, textOf, splitTags, sanitizePrompt, parseLou, GEN, GEN_DEFAULT, optionsOf, composePrompt, surprise, analyse, buildOverrides, buildWorkflow, TEMPLATE, family, FAMILIES, sampleOne, countChoices, readInfo,
    collectUrls, niceName, presetFor, SAMPLERS, SCHEDULERS };
})(typeof window !== "undefined" ? window : globalThis);
