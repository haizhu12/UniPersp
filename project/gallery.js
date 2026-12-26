// Image files are the original inputs and single-image outputs, in video order.
const examples = [
  {"file":"078-frame","id":"078","scale":"1.00×","title":"Move the frame behind the toy","note":"The wooden frame crosses the table. The toy hides its lower right corner."},
  {"file":"144-bust","id":"144","scale":"1.18×","title":"Bring the bust in front of the plant","note":"The bust starts behind the white pot. After the move, it covers part of the pot."},
  {"file":"090-tripod","id":"090","scale":"1.20×","title":"Enlarge the tripod and move it right","note":"The tripod moves across the yellow tabletop. Look at the spacing between its legs."},
  {"file":"174-dish","id":"174","scale":"0.68×","title":"Move the dish behind the bottle","note":"The dish moves left and becomes smaller. Its right edge disappears behind the bottle."},
  {"file":"111-jar","id":"R111","scale":"1.00×","title":"Move the jar across the mat","note":"Look at the printed pattern where the jar used to sit and the shadow at its new position."},
  {"file":"063-carton","id":"R063","scale":"1.00×","title":"Move the carton between the drinks","note":"The carton moves into the gap between the bottle and the glass. Check the reflection on the tabletop."},
  {"file":"142-pump","id":"R142","scale":"1.00×","title":"Move the pump bottle in front of the can","note":"Look at the right edge of the can and the shadow at the base of the pump bottle."},
  {"file":"061-train","id":"T061","scale":"1.25×","title":"Bring the toy train closer","note":"Compare the wheels and the pull cord with the next example, which adds a railing."},
  {"file":"062-train-rail","id":"T062","scale":"1.25×","title":"Bring the train closer, behind the railing","note":"The train follows the same motion as in T061. Parts of the train remain visible through the gaps."},
  {"file":"041-seat","id":"T041","scale":"0.75×","title":"Move the swing seat farther away","note":"The seat shrinks and moves to the right. Compare its outline with the next example."},
  {"file":"042-seat-panel","id":"T042","scale":"0.75×","title":"Move the swing seat behind the panel","note":"The panel hides part of the seat. In both seat examples, UniPersp uses the global transform alone."}
];

const find = id => document.getElementById(id);
const film = find("film");
const stage = find("stage");
const wipe = find("wipe");
const pair = find("pair");
const slider = find("slider");
let current = 0;
let request = 0;

const file = (item, kind) => "figures/" + item.file + "-" + kind + ".png";
const label = item => (item.id.startsWith("T") ? "T-Edit " : "ObjMove-A ") + item.id.replace(/^R/, "");
const thumbButtons = examples.map((item, index) => {
  const button = document.createElement("button");
  const image = new Image();
  image.alt = "";
  image.src = file(item, "unipersp");
  button.title = label(item) + " · " + item.title;
  button.setAttribute("aria-label", button.title);
  button.setAttribute("aria-pressed", String(index === 0));
  button.append(image);
  button.addEventListener("click", () => show(index));
  film.append(button);
  return button;
});

function setHint() {
  find("hint").textContent = wipe.hidden
    ? "Choose a thumbnail to compare the source and the edit. Switch to Slider to inspect the same region in both images."
    : "Drag the divider or focus it and use the arrow keys. The source is on the left and the edit is on the right.";
}

async function show(index) {
  const ticket = ++request;
  current = (index + examples.length) % examples.length;
  const item = examples[current];
  stage.setAttribute("aria-busy", "true");
  const images = ["source", "unipersp"].map(kind => {
    const image = new Image();
    image.src = file(item, kind);
    return image;
  });
  // Switch the two images together, even on slower connections.
  try {
    await Promise.all(images.map(image => image.decode()));
  } catch {
    if (ticket !== request) return;
    stage.removeAttribute("aria-busy");
    find("hint").textContent = "Could not load both images. Choose the thumbnail again to retry.";
    return;
  }
  if (ticket !== request) return;
  find("source").src = images[0].src;
  find("output").src = images[1].src;
  find("source").alt = label(item) + " before the edit";
  find("output").alt = "UniPersp result for " + label(item) + ". " + item.note;
  find("num").textContent = String(current + 1).padStart(2, "0");
  find("action").textContent = item.title;
  find("detail").textContent = item.note;
  find("meta").textContent = label(item) + "  ·  Scale " + item.scale;
  thumbButtons.forEach((button, i) => button.setAttribute("aria-pressed", String(current === i)));
  stage.removeAttribute("aria-busy");
  setHint();
}

function compare(split) {
  stage.classList.toggle("split", split);
  pair.setAttribute("aria-pressed", String(!split));
  slider.setAttribute("aria-pressed", String(split));
  wipe.hidden = !split;
  setHint();
}

pair.addEventListener("click", () => compare(false));
slider.addEventListener("click", () => compare(true));
wipe.addEventListener("input", () => stage.style.setProperty("--cut", wipe.value + "%"));
find("prev").addEventListener("click", () => show(current - 1));
find("next").addEventListener("click", () => show(current + 1));
find("examples").addEventListener("keydown", event => {
  if (event.target === wipe || event.altKey || event.ctrlKey || event.metaKey) return;
  if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
  event.preventDefault();
  const next = (current + (event.key === "ArrowLeft" ? -1 : 1) + examples.length) % examples.length;
  if (film.contains(event.target)) thumbButtons[next].focus({preventScroll:true});
  show(next);
});

const methodVideo = find("method-reel");
const methodToggle = find("method-toggle");

const musicButton = find("method-sound");
let waitingForSound = false;
let started = false;

function updateMusicButton() {
  const audible = !methodVideo.muted && methodVideo.volume > 0;
  if (!methodVideo.muted || methodVideo.volume === 0) waitingForSound = false;
  // Show the actual sound setting even before the video enters the viewport.
  // Only offer a one-click unlock if the browser rejected audible playback.
  if (waitingForSound) {
    musicButton.removeAttribute("aria-pressed");
    musicButton.title = "Your browser blocked audio autoplay. Click to hear the music.";
  } else {
    musicButton.setAttribute("aria-pressed", String(audible));
    musicButton.removeAttribute("title");
  }
  musicButton.setAttribute("aria-label", waitingForSound ? "Play music" : "Background music");
  musicButton.querySelector("span").textContent = waitingForSound ? "Play music" : (audible ? "Music on" : "Music off");
}

function enableMusic() {
  if (methodVideo.volume === 0) methodVideo.volume = 0.5;
  methodVideo.muted = false;
  updateMusicButton();
}

musicButton.addEventListener("click", () => {
  if (waitingForSound || methodVideo.muted || methodVideo.volume === 0) {
    enableMusic();
  } else {
    methodVideo.muted = true;
    updateMusicButton();
  }
});
methodVideo.addEventListener("playing", () => {
  started = true;
  updateMusicButton();
});
methodVideo.addEventListener("volumechange", updateMusicButton);
updateMusicButton();

function updateMethodToggle() {
  methodToggle.classList.toggle("is-playing", !methodVideo.paused);
  methodToggle.textContent = methodVideo.paused ? "Play" : "Pause";
}
for (const event of ["play", "pause", "ended"]) {
  methodVideo.addEventListener(event, updateMethodToggle);
}
updateMethodToggle();

function playMethod() {
  methodVideo.play().catch(updateMethodToggle);
}
methodToggle.addEventListener("click", () => {
  if (methodVideo.paused) {
    if (waitingForSound) enableMusic();
    playMethod();
  } else {
    methodVideo.pause();
  }
});

// First try the requested soundtrack. A browser policy may require a user
// gesture for audio, but the animation can still start without one.
async function autoplayMethod() {
  if (!find("reel").paused || !methodVideo.paused || started || methodVideo.played.length) return;
  try {
    await methodVideo.play();
  } catch (error) {
    if (error.name !== "NotAllowedError" || methodVideo.muted || !find("reel").paused) return;
    waitingForSound = true;
    methodVideo.muted = true;
    updateMusicButton();
    try {
      await methodVideo.play();
    } catch (retryError) {
      if (retryError.name === "NotAllowedError" && waitingForSound) enableMusic();
      updateMethodToggle();
    }
  }
}

// Keep the first play request inside the user's Videos click when possible.
document.querySelector('nav a[href="#method-video"]').addEventListener("click", event => {
  if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  if (waitingForSound && !methodVideo.paused) enableMusic();
  else autoplayMethod();
});

// After a muted start, the viewer may interact with the gallery and return.
// Retry sound only on re-entry and only while the video is still playing.
if ("IntersectionObserver" in window) {
  const firstView = new IntersectionObserver(entries => {
    if (!entries.some(entry => entry.intersectionRatio >= 0.3)) return;
    if (waitingForSound && !methodVideo.paused && navigator.userActivation?.hasBeenActive) {
      enableMusic();
    } else if (!started) {
      autoplayMethod();
    }
    if (started && !waitingForSound) firstView.disconnect();
  }, {threshold: 0.3});
  firstView.observe(methodVideo);
} else {
  autoplayMethod();
}

const players = document.querySelectorAll("video");
for (const video of players) {
  video.addEventListener("play", () => {
    for (const other of players) {
      if (other !== video && !other.paused) other.pause();
    }
  });
}

for (const button of document.querySelectorAll("[data-time]")) {
  const video = button.closest("section").querySelector("video");
  button.addEventListener("click", () => {
    video.currentTime = Number(button.dataset.time);
    video.play().catch(() => video.focus());
    video.scrollIntoView({block:"center"});
  });
}

document.documentElement.classList.add("ready");
