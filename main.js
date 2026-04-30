// Smart Health Risk Prediction System - Main JS
document.addEventListener('DOMContentLoaded', function() {
    // Animate elements on scroll
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('animate-in');
            }
        });
    }, { threshold: 0.1 });

    document.querySelectorAll('.form-group-card, .feature-card, .stat-card, .viz-card, .recommendation-item').forEach(el => {
        observer.observe(el);
    });

    // BMI Calculator helper
    const bmiInput = document.getElementById('bmi');
    if (bmiInput) {
        bmiInput.addEventListener('input', function() {
            const val = parseFloat(this.value);
            const hint = this.nextElementSibling;
            if (hint) {
                if (val < 18.5) hint.textContent = 'Underweight';
                else if (val < 25) hint.textContent = 'Normal weight';
                else if (val < 30) hint.textContent = 'Overweight';
                else hint.textContent = 'Obese';
            }
        });
    }

    // Smooth scroll
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function(e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute('href'));
            if (target) target.scrollIntoView({ behavior: 'smooth' });
        });
    });
});
