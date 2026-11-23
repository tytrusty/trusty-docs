// Docs videos are muted. With motion allowed they play while on screen,
// without controls, like an animated image: a looping video pauses when
// scrolled away and resumes when back; a video without `loop` (the home-page
// teaser) plays once, the first time it is seen, and then stays on its last
// frame. A gallery video repeats like a looping one, but waits on its last
// frame before it starts again. With "reduce motion" set they stay paused on
// their poster and keep their controls. Without JS, the poster and controls
// from the HTML are all there is.
(function () {
  var GALLERY_PAUSE_MS = 2000;
  function repeats(v) { return v.loop || v.closest(".gallery") !== null; }
  function setup() {
    var videos = document.querySelectorAll("video.shot");
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    videos.forEach(function (v) { v.controls = false; });
    function play(v) {
      if ((!repeats(v) && v.dataset.played) || v.dataset.waiting) return;
      v.dataset.played = "1";
      v.play().catch(function () {});
    }
    videos.forEach(function (v) {
      if (v.loop || !v.closest(".gallery")) return;
      v.addEventListener("ended", function () {
        v.dataset.waiting = "1";
        setTimeout(function () {
          delete v.dataset.waiting;
          if (v.dataset.visible) play(v);
        }, GALLERY_PAUSE_MS);
      });
    });
    if (!("IntersectionObserver" in window)) {
      videos.forEach(play);
      return;
    }
    var seen = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) {
          e.target.dataset.visible = "1";
          play(e.target);
        } else {
          delete e.target.dataset.visible;
          if (repeats(e.target)) e.target.pause();
        }
      });
    }, { threshold: 0.25 });
    videos.forEach(function (v) { seen.observe(v); });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", setup);
  else setup();
})();
