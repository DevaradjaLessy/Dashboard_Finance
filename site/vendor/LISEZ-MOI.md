# Bibliothèques tierces servies par la page

`anthropic-sdk.js` est la bibliothèque officielle d'Anthropic pour JavaScript (`@anthropic-ai/sdk`, version 1.25.0,
licence Apache-2.0, https://github.com/anthropics/anthropic-sdk-typescript), regroupée en un seul fichier pour le
navigateur. L'assistant de discussion (`chat.js`) la charge seulement quand on lui parle avec un modèle Claude.

Elle est servie par la page elle-même, et non par un serveur tiers : aucun code extérieur n'est chargé au moment où
l'utilisateur saisit sa clé.

Pour la reconstruire (par exemple pour une version plus récente) :

    mkdir sdk && cd sdk && npm init -y && npm install @anthropic-ai/sdk esbuild
    cat > entry.mjs <<'JS'
    export { default as Anthropic, APIError, APIUserAbortError, APIConnectionError, AuthenticationError, RateLimitError,
             BadRequestError, PermissionDeniedError, NotFoundError } from "@anthropic-ai/sdk";
    JS
    npx esbuild entry.mjs --bundle --format=esm --minify --platform=browser --target=es2020 --legal-comments=none \
      --outfile=anthropic-sdk.js
