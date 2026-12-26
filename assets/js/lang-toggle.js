// EN / 中 language switch. English is the default.
//
// Loaded synchronously from _includes/header.liquid (top of <body>), so the
// stored choice is applied to <html data-lang> before any content paints and
// the CSS in _sass/_custom.scss hides the other language without a flash.
//
// Content markup:
//   <div class="lang-en" markdown="1"> ... </div>
//   <div class="lang-zh" lang="zh-CN" markdown="1"> ... </div>
// Post titles: front matter `title` (English) + `title_zh`.
// UI strings (nav labels, section headings): _data/i18n.yml.
//
// `?lang=zh` / `?lang=en` in the URL also sets (and remembers) the language.
(function () {
  "use strict";

  var STORAGE_KEY = "site-lang";
  var root = document.documentElement;

  function normalize(lang) {
    return lang === "zh" ? "zh" : "en";
  }

  function readInitialLang() {
    var lang = "en";
    try {
      var fromUrl = new URLSearchParams(window.location.search).get("lang");
      if (fromUrl === "en" || fromUrl === "zh") {
        localStorage.setItem(STORAGE_KEY, fromUrl);
      }
      lang = normalize(localStorage.getItem(STORAGE_KEY));
    } catch (e) {
      // localStorage can be unavailable (privacy mode); fall back to English.
    }
    return lang;
  }

  var defaultLang = root.getAttribute("lang") || "en";

  function setRootLang(lang) {
    root.setAttribute("data-lang", lang);
    root.setAttribute("lang", lang === "zh" ? "zh-CN" : defaultLang);
  }

  // Runs immediately, before the page body renders.
  setRootLang(readInitialLang());

  var data = { strings: {}, page: {}, posts: {} };
  var originalDocTitle = null;

  function loadData() {
    var el = document.getElementById("site-i18n");
    if (!el) return;
    try {
      var parsed = JSON.parse(el.textContent);
      data.strings = parsed.strings || {};
      data.page = parsed.page || {};
      data.posts = parsed.posts || {};
    } catch (e) {
      // Malformed data only disables the title/label swaps; content blocks still toggle via CSS.
    }
  }

  function pathOf(href) {
    try {
      return new URL(href, window.location.href).pathname.replace(/index\.html$/, "");
    } catch (e) {
      return null;
    }
  }

  // First non-empty text node of an element (keeps icons / sr-only spans intact).
  function firstTextNode(el) {
    for (var i = 0; i < el.childNodes.length; i++) {
      var node = el.childNodes[i];
      if (node.nodeType === 3 && node.nodeValue.trim()) return node;
    }
    return null;
  }

  // Swap a UI string (nav label, heading) if it has a translation in _data/i18n.yml.
  function translateLabel(el, lang) {
    var node = firstTextNode(el);
    if (!node) return;
    if (el.dataset.i18nEn === undefined) {
      var key = node.nodeValue.trim();
      if (!Object.prototype.hasOwnProperty.call(data.strings, key.toLowerCase())) return;
      el.dataset.i18nEn = key;
    }
    var en = el.dataset.i18nEn;
    var text = lang === "zh" ? data.strings[en.toLowerCase()] : en;
    node.nodeValue = node.nodeValue.replace(node.nodeValue.trim(), text);
  }

  // Swap a post title rendered by a gem template (latest posts, related posts, ...).
  function translatePostLink(a, lang) {
    if (a.children.length) return; // only plain-text links; bilingual markup handles itself
    var entry = data.posts[pathOf(a.getAttribute("href"))];
    if (!entry || !entry.zh) return;
    if (!a.dataset.i18nPost) {
      var text = a.textContent.trim();
      if (text !== entry.en && text !== entry.zh) return;
      a.dataset.i18nPost = "1";
    }
    a.textContent = lang === "zh" ? entry.zh : entry.en;
  }

  function applyLang(lang) {
    var i;

    var labels = document.querySelectorAll("#navbar .nav-link, #navbar .dropdown-item, .post h2, .post h2 > a, .post p.mb-2");
    for (i = 0; i < labels.length; i++) translateLabel(labels[i], lang);

    var links = document.querySelectorAll("a[href]");
    for (i = 0; i < links.length; i++) translatePostLink(links[i], lang);

    // Current post: <h1 class="post-title"> and the browser tab title.
    if (data.page && data.page.zh) {
      var h1 = document.querySelector(".post-header .post-title");
      if (h1) h1.textContent = lang === "zh" ? data.page.zh : data.page.en;
      if (originalDocTitle === null) originalDocTitle = document.title;
      document.title = lang === "zh" ? originalDocTitle.replace(data.page.en, data.page.zh) : originalDocTitle;
    }

    var opts = document.querySelectorAll("#lang-toggle .lang-opt");
    for (i = 0; i < opts.length; i++) {
      opts[i].classList.toggle("active", opts[i].getAttribute("data-lang-opt") === lang);
    }
  }

  function setLang(lang) {
    lang = normalize(lang);
    try {
      localStorage.setItem(STORAGE_KEY, lang);
    } catch (e) {}
    setRootLang(lang);
    applyLang(lang);
  }

  document.addEventListener("DOMContentLoaded", function () {
    loadData();
    applyLang(normalize(root.getAttribute("data-lang")));

    var button = document.getElementById("lang-toggle");
    if (button) {
      button.addEventListener("click", function () {
        setLang(root.getAttribute("data-lang") === "zh" ? "en" : "zh");
      });
    }
  });
})();
