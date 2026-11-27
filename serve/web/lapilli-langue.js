/* (Lapilli, V100) The page in English or in French.
 *
 * The language is the one chosen with the EN/FR button of the header, kept in this browser; without a choice, the browser's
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

/** The EN/FR button of the header: it says the language shown, and a click takes the other one (the page reloads). */
function brancherLangue() {
  const b = document.getElementById("langue");
  if (!b) return;
  b.textContent = LANGUE.toUpperCase();
  b.addEventListener("click", () => {
    try { localStorage.setItem("lapilli-langue", LANGUE === "fr" ? "en" : "fr"); } catch (_) { return; }
    location.reload();
  });
}

traduirePage();
brancherLangue();
