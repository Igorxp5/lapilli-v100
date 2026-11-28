/* (Lapilli, V100) The page in English or in French.
 *
 * The language is the one chosen in About → Page settings, kept in this browser; without a choice, the browser's
 * own (French when it asks for French, English otherwise). It is set once, before the other scripts run (this file is
 * loaded first): they write their texts through tr(english, french), and the HTML's French texts sit beside the English ones
 * in data-fr attributes, put in place here. Changing the language reloads the page (every text is written again).
 * Only the page's own texts change: what the model writes, what you type, and the server's own messages stay as they are.
 */
"use strict";

const LANGUE = (() => {
  try {
    const l = localStorage.getItem("lapilli-langue");
    if (l === "fr" || l === "en") return l;
  } catch (_) { /* private browsing: the browser's language */ }
  return /^fr\b/i.test(navigator.language || "") ? "fr" : "en";
})();
const LOCALE = LANGUE === "fr" ? "fr-FR" : "en-US";

/** The text in the page's language: the English one, or the French one beside it. */
function tr(en, fr) {
  return LANGUE === "fr" && fr != null ? fr : en;
}

/** Plural helper: tr(n === 1 ? one : many) for both languages at once. French counts 0 and 1 as singular. */
function trN(n, enUn, enPlus, frUn, frPlus) {
  if (LANGUE === "fr") return Math.abs(n) < 2 ? frUn : frPlus;
  return n === 1 ? enUn : enPlus;
}

/** The HTML's French texts, put in place once, before the other scripts read the page. */
function traduirePage(racine = document) {
  if (LANGUE !== "fr") return;
  document.documentElement.lang = "fr";
  for (const el of racine.querySelectorAll("[data-fr]")) el.textContent = el.dataset.fr;
  // an element with icons or fields beside its words: only its own words change (its children stay the same elements)
  for (const el of racine.querySelectorAll("[data-fr-texte]")) {
    const n = [...el.childNodes].find(x => x.nodeType === 3 && x.textContent.trim());
    if (n) n.textContent = n.textContent.replace(n.textContent.trim(), el.dataset.frTexte);
  }
  for (const el of racine.querySelectorAll("[data-fr-html]")) el.innerHTML = el.dataset.frHtml;
  // the welcome suggestions: the message a click sends, in the page's language
  for (const el of racine.querySelectorAll("[data-fr-q]")) el.dataset.q = el.dataset.frQ;
  for (const a of ["title", "placeholder", "aria-label", "alt"]) {
    for (const el of racine.querySelectorAll(`[data-fr-${a}]`)) el.setAttribute(a, el.getAttribute(`data-fr-${a}`));
  }
}

/** Texts the SERVER writes in English (its images catalog, its install checks, its errors), said in the page's language
 *  where they are shown: each known form (its numbers kept), anything else as it is. */
const SERVEUR_FR = [
  [/^Fast\. Makes images, and edits them from reference images\.$/, () => "Rapide. Crée des images, et les modifie à partir d'images de référence."],
  [/^Slower and finer, with guidance and a negative prompt\.$/, () => "Plus lent et plus fin, avec le guidage et ce qu'il faut éviter."],
  [/^Edits your images in (\d+) steps, about four times faster\.$/, (n) => `Modifie tes images en ${n}\u00a0étapes, environ quatre fois plus vite.`],
  [/^Edits your images and keeps faces, objects and text as they are\.$/, () => "Modifie tes images en gardant tels quels les visages, les objets et le texte."],
  [/^Makes videos of up to (\d+) seconds from a prompt, or brings a start image to life\.$/,
   (n) => `Crée des vidéos de ${n}\u00a0secondes au plus à partir d'une description, ou anime une image de départ.`],
  [/^Makes videos with their sound, up to (\d+) seconds, from a prompt or a start image\.$/,
   (n) => `Crée des vidéos avec leur son, de ${n}\u00a0secondes au plus, à partir d'une description ou d'une image de départ.`],
  [/^FFmpeg, GPL \(for the videos\)$/, () => "FFmpeg, GPL (pour les vidéos)"],
  [/^the image server stopped during the job$/, () => "le serveur d'images s'est arrêté pendant la création"],
  [/^It needs ([\d.]+) GB free on this disk; ([\d.]+) GB are free\.$/,
   (a, b) => `Il faut ${a.replace(".", ",")}\u00a0Go de libre sur ce disque\u00a0; il y en a ${b.replace(".", ",")}\u00a0Go.`],
];
function trServeur(t) {
  if (LANGUE !== "fr" || !t) return t;
  const s = String(t);
  for (const [re, fr] of SERVEUR_FR) { const m = s.match(re); if (m) return fr(...m.slice(1)); }
  return s;
}

/** The language choice of About → Page settings (two buttons, English and Français): the one shown is checked, a click on
 *  the other reloads the page in it. (Not in the header: on a phone the header has no room left for it, measured.) */
function brancherLangue() {
  const g = document.getElementById("langue");
  if (!g) return;
  for (const b of g.querySelectorAll("[data-v]")) {
    b.setAttribute("aria-checked", String(b.dataset.v === LANGUE));
    b.addEventListener("click", () => {
      if (b.dataset.v === LANGUE) return;
      try { localStorage.setItem("lapilli-langue", b.dataset.v); } catch (_) { return; }
      location.reload();
    });
  }
}

traduirePage();
brancherLangue();
