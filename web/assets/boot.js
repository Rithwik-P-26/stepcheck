/* The kit's two head lines (starter.html), moved to a same-origin file because the API sends a strict
   CSP (script-src 'self'): the hero's words wait for motion.js (700 ms safety mark), and the moments
   guard (2.5 s safety mark). Load as a plain, blocking <script> after the stylesheets. */
document.documentElement.classList.add('m-enter', 'mo-js');
setTimeout(() => document.documentElement.classList.add('m-enter-done'), 700);
setTimeout(() => document.documentElement.classList.add('mo-safe'), 2500);
