// The front-end extension runs in the browser inside ComfyUI. ECMAScript 2026 is the language level.
const browser = Object.fromEntries(
  [
    "window",
    "document",
    "navigator",
    "fetch",
    "URL",
    "Element",
    "globalThis",
    "requestAnimationFrame",
    "cancelAnimationFrame",
  ].map((name) => [name, "readonly"]),
);

export default [
  {
    files: ["web/**/*.js", "*.mjs"],
    languageOptions: { ecmaVersion: 2026, sourceType: "module", globals: browser },
    linterOptions: { reportUnusedDisableDirectives: "error" },
    rules: {
      "no-undef": "error",
      "no-unused-vars": "error",
      "no-redeclare": "error",
      "no-shadow": "error",
      "no-var": "error",
      "prefer-const": "error",
      eqeqeq: ["error", "always"],
      "no-unreachable": "error",
      "no-dupe-keys": "error",
      "no-constant-condition": "error",
      "no-self-compare": "error",
      "no-useless-return": "error",
      "prefer-template": "error",
      "object-shorthand": "error",
      "prefer-object-has-own": "error",
      "no-implicit-coercion": ["error", { allow: ["!!"] }],
    },
  },
];
