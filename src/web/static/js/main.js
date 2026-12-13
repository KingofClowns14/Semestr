document.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('[data-sync-target]').forEach((rangeEl) => {
    const targetId = rangeEl.getAttribute('data-sync-target');
    const numberEl = document.getElementById(targetId);
    if (!numberEl) return;

    if (numberEl.value !== '') {
      rangeEl.value = numberEl.value;
    }

    rangeEl.addEventListener('input', () => {
      numberEl.value = rangeEl.value;
    });

    numberEl.addEventListener('input', () => {
      if (numberEl.value !== '') {
        rangeEl.value = numberEl.value;
      }
    });
  });
});