// Chapter X's second live figure (kind adapter-ladder-4a): the view of adapter-ladder.js, mounted on
// the 4A sweep alone (its data file holds only that sweep). It imports that module as a separate copy
// that mounts this kind, with the version the page gave adapter-ladder.js (whose version covers every
// adapter-ladder file), so the two never mix versions.
const own = new URL(import.meta.url).search;
const main = document.querySelector('script[type="module"][src*="demos/ga/adapter-ladder.js"]');
const u = new URL(`./adapter-ladder.js${main ? new URL(main.src).search : own}`, import.meta.url);
u.searchParams.set("as", "adapter-ladder-4a");
await import(u.href);
