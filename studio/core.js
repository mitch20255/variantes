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

  g.StudioCore = { analyse, buildOverrides, buildWorkflow, TEMPLATE, family, FAMILIES, sampleOne, countChoices, readInfo,
    collectUrls, niceName, presetFor, SAMPLERS, SCHEDULERS };
})(typeof window !== "undefined" ? window : globalThis);
