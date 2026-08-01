/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        // Slate base, matching the vanilla app.css palette
        bg: {
          0: "#0b0f15",
          1: "#11161f",
          2: "#161d28",
          3: "#1c2532",
        },
        line: {
          DEFAULT: "#243042",
          soft:    "#1c2532",
        },
        ink: {
          DEFAULT: "#e6ebf2",
          soft:    "#a8b3c2",
          dim:     "#6b7787",
        },
        accent: {
          DEFAULT: "#7dd3fc",   // sky-300
          deep:    "#38bdf8",   // sky-400
        },
        good: "#4ade80",
        warn: "#fbbf24",
        bad:  "#f87171",
        // Role colours match the CLI emoji conventions
        role: {
          Backend:       "#60a5fa",  // ⚙️ blue-400
          Frontend:      "#c084fc",  // 🖥️ violet-400
          Mobile:        "#34d399",  // 📱 emerald-400
          DevOps:        "#fbbf24",  // 🚀 amber-400
          DataScientist: "#f472b6",  // 📊 pink-400
        },
      },
      fontFamily: {
        sans: [
          "ui-sans-serif", "system-ui", "-apple-system",
          "Segoe UI", "Roboto", "Helvetica Neue", "Arial", "sans-serif",
        ],
        mono: [
          "ui-monospace", "SF Mono", "Menlo", "Monaco", "Consolas",
          "Liberation Mono", "Courier New", "monospace",
        ],
      },
      keyframes: {
        spin: { to: { transform: "rotate(360deg)" } },
        fadein: { "0%": { opacity: "0", transform: "translateY(2px)" }, "100%": { opacity: "1", transform: "translateY(0)" } },
      },
      animation: {
        "spin-slow": "spin 0.8s linear infinite",
        fadein: "fadein 0.18s ease-out",
      },
    },
  },
  plugins: [],
};
