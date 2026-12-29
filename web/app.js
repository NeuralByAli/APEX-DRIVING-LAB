const form = document.querySelector('#experiment');
const status = document.querySelector('#status');
const replayStatus = document.querySelector('#replay-status');
const results = document.querySelector('#results');
const trials = document.querySelector('#trials');
const canvas = document.querySelector('#track');
const ctx = canvas.getContext('2d');
let replayId = 0;
let latestRun = null;
const downloadButton = document.createElement('button');
downloadButton.type = 'button';
downloadButton.textContent = 'Download experiment JSON';
downloadButton.disabled = true;
results.querySelector('h2').after(downloadButton);

downloadButton.addEventListener('click', () => {
  if (!latestRun) return;
  const run = latestRun;
  const file = new Blob([JSON.stringify(run, null, 2) + '\n'], { type: 'application/json' });
  const url = URL.createObjectURL(file);
  const link = document.createElement('a');
  link.href = url;
  link.download = `apex-seed-${run.seed}-g${run.history.length}-p${run.population}-t${run.traffic}.json`;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 0);
});

async function request(endpoint, data) {
  const response = await fetch('/api/' + endpoint, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data)
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}

function draw(replay, frame) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.beginPath();
  replay.path.forEach(([x, y], index) => index ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
  ctx.closePath();
  ctx.lineJoin = 'round';
  ctx.strokeStyle = '#556565';
  ctx.lineWidth = replay.edge * 2;
  ctx.stroke();
  frame.forEach(([x, y, heading], index) => {
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(heading);
    ctx.fillStyle = index ? '#f7ac66' : '#93f5bd';
    ctx.fillRect(-11, -5.5, 22, 11);
    ctx.restore();
  });
}

async function play(run, trial, driver) {
  const id = ++replayId;
  replayStatus.textContent = 'Loading replay…';
  try {
    const replay = await request('replay', {
      traffic: run.traffic, route: trial.route_id, variant: trial.variant, weights: run[driver].weights
    });
    if (id !== replayId) return;
    replayStatus.textContent = `${trial.route} · ${replay.outcome} · ${replay.seconds.toFixed(1)} s`;
    const start = performance.now();
    function step(now) {
      if (id !== replayId) return;
      const index = Math.min(Math.floor((now - start) / 50), replay.frames.length - 1);
      draw(replay, replay.frames[index]);
      if (index < replay.frames.length - 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  } catch (error) {
    if (id === replayId) replayStatus.textContent = error.message;
  }
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  const submit = form.querySelector('button');
  submit.disabled = true;
  results.hidden = true;
  latestRun = null;
  downloadButton.disabled = true;
  replayId++;
  status.textContent = 'Training in Python…';
  try {
    const config = Object.fromEntries(Array.from(new FormData(form), ([key, value]) => [key, Number(value)]));
    const run = await request('train', config);
    trials.replaceChildren();
    for (const trial of run.trials) {
      const row = trials.insertRow();
      row.insertCell().textContent = trial.route;
      row.insertCell().textContent = trial.variant;
      for (const driver of ['initial', 'champion']) {
        const result = trial[driver];
        const button = document.createElement('button');
        button.textContent = `${result.outcome} · ${Math.round(result.progress * 100)}%`;
        button.addEventListener('click', () => play(run, trial, driver));
        row.insertCell().append(button);
      }
    }
    const count = driver => run.trials.filter(trial => trial[driver].outcome === 'Finished').length;
    status.textContent = `Held-out laps completed: ${count('initial')}/6 initially, ${count('champion')}/6 after training.`;
    replayStatus.textContent = 'Select a result to replay that driver.';
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    latestRun = run;
    downloadButton.disabled = false;
    results.hidden = false;
  } catch (error) {
    status.textContent = error.message;
  } finally {
    submit.disabled = false;
  }
});
