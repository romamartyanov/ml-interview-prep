import { LOCALES } from "../i18n/locales";
/** getStaticPaths for pages that exist once per language. */
export const langPaths = () => LOCALES.map((lang) => ({ params: { lang } }));
