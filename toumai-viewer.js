import './assets/vendor/model-viewer.min.js';

const model = document.querySelector('#toumai-model');
const stage = model.closest('.toumai-stage');
const rotationControl = stage.querySelector('.rotation-control');
const motionPreference = window.matchMedia('(prefers-reduced-motion: reduce)');

function setRotation(isRotating) {
  model.toggleAttribute('auto-rotate', isRotating);
  rotationControl.toggleAttribute('data-rotating', isRotating);
  const label = isRotating ? 'Pause logo rotation' : 'Resume logo rotation';
  rotationControl.setAttribute('aria-label', label);
  rotationControl.title = label;
}

model.addEventListener('load', () => {
  stage.classList.add('is-ready');
  rotationControl.hidden = false;
});
model.addEventListener('error', () => {
  stage.classList.remove('is-ready');
  rotationControl.hidden = true;
});
rotationControl.addEventListener('click', () => {
  setRotation(!model.hasAttribute('auto-rotate'));
});
motionPreference.addEventListener('change', () => setRotation(!motionPreference.matches));

setRotation(!motionPreference.matches);
model.src = new URL('./assets/toumai-emblem.glb', import.meta.url).href;
