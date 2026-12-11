window.dash_clientside = Object.assign({}, window.dash_clientside, {
    kpi: {
        animate: function (values) {
            if (!values || !Array.isArray(values)) {
                return window.dash_clientside.no_update;
            }

            const ids = ["kpi-rows", "kpi-stores", "kpi-mean-sales", "kpi-promo-share"];
            const duration = 650; // مدة الحركة بالمللي ثانية

            values.forEach((rawVal, idx) => {
                const el = document.getElementById(ids[idx]);
                if (!el) return;

                const text = String(rawVal ?? "–").trim();
                const match = text.match(/^([^\d.-]*)([\d,.]+)(.*)$/);

                // إذا كانت القيمة نصاً غير رقمي مثل "–"
                if (!match) {
                    el.textContent = text;
                    return;
                }

                const prefix = match[1];
                const numStr = match[2].replace(/,/g, "");
                const suffix = match[3];
                const target = parseFloat(numStr);
                const decimals = (numStr.split(".")[1] || "").length;

                if (isNaN(target)) {
                    el.textContent = text;
                    return;
                }

                const start = 0;
                const startTime = performance.now();

                function step(now) {
                    const progress = Math.min((now - startTime) / duration, 1);
                    // دالة easing لتباطؤ ناعم في نهاية العد
                    const eased = 1 - Math.pow(1 - progress, 3);
                    const current = start + (target - start) * eased;

                    const formatted = current.toLocaleString("en-US", {
                        minimumFractionDigits: decimals,
                        maximumFractionDigits: decimals,
                    });

                    el.textContent = `${prefix}${formatted}${suffix}`;

                    if (progress < 1) {
                        requestAnimationFrame(step);
                    } else {
                        el.textContent = text;
                    }
                }

                requestAnimationFrame(step);
            });

            return window.dash_clientside.no_update;
        },
    },
});