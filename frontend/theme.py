"""Small CSS layer over native Streamlit theming and explicitly keyed containers."""

import streamlit as st


def apply_theme() -> None:
    """Add layout and editorial styling without targeting generated CSS or hiding controls."""
    st.html(
        """
        <style>
        .block-container { max-width: 1440px; padding: 3.8rem 2.4rem 2.5rem; }
        h1, h2, h3 { letter-spacing: -.035em; }
        .st-key-studio_page_header h1 { padding: .25rem 0 .35rem; }
        .st-key-studio_page_header { gap: .2rem; }
        [class*="st-key-studio_card_"] h3 { padding: .15rem 0 .3rem; }
        .studio-brand { display: flex; align-items: center; gap: .8rem; padding: .25rem 0 1.6rem;
            font-size: 1.08rem; font-weight: 700; letter-spacing: -.03em; }
        .studio-brand small { display: block; color: #8e9bb4; font-size: .56rem;
            font-weight: 600; letter-spacing: .13em; margin-top: .3rem; }
        .studio-monogram { display: flex; align-items: center; justify-content: center;
            background: #252342; border: 1px solid #49416b; border-radius: 12px;
            width: 42px; height: 42px; color: #e5ddff; font-size: 1.4rem; }
        .studio-monogram span { color: #b2ffb4; }
        .st-key-studio_navigation { gap: .35rem; }
        .st-key-studio_navigation button { justify-content: flex-start !important; text-align: left;
            min-height: 2.8rem; border: 1px solid transparent; border-radius: 9px;
            box-shadow: none; transition: background .15s, border-color .15s; }
        .st-key-studio_navigation button:hover { border-color: #645786; }
        .st-key-studio_navigation button > div { width: 100%; justify-content: flex-start; }
        [class*="st-key-studio_nav_idle_"] button { background: transparent; }
        [class*="st-key-studio_nav_active_"] button { background: #302749 !important;
            border-color: #69508e !important; color: #eadfff !important; }
        .st-key-studio_mode { padding: .85rem; background: #151a27; }
        .studio-overline { color: #9ba8c0; font-size: .69rem; font-weight: 650;
            letter-spacing: .13em; text-transform: uppercase; margin-bottom: .25rem; }
        .studio-status { display: flex; align-items: center; flex-wrap: wrap; gap: .65rem;
            border-bottom: 1px solid #252c3e; padding: .15rem 0 .8rem; margin-bottom: 1rem;
            font-size: .78rem; color: #a7b2c8; }
        .studio-tag { display: inline-flex; align-items: center; width: fit-content;
            border: 1px solid #3e4d68; border-radius: 6px; padding: .24rem .55rem;
            font-size: .66rem; font-weight: 650; letter-spacing: .06em; color: #c6d2ec;
            background: #1b2334; }
        .studio-tag.demo { border-color: #71562c; background: #30261b; color: #f5cd8a; }
        .studio-tag.accent { border-color: #62528b; background: #302749; color: #d3c4ff; }
        .st-key-studio_hero { border: 1px solid #3b3557; border-radius: 18px; padding: 1.6rem;
            background: radial-gradient(ellipse at 85% 10%, #352653 0%, transparent 65%), #181a2b; }
        .st-key-studio_hero h2 { font-size: clamp(1.8rem, 3vw, 2.65rem); line-height: 1.13;
            max-width: 650px; padding: .25rem 0 .4rem; }
        .studio-loop { padding: 1.2rem; border: 1px solid #504364; border-radius: 12px;
            background: #141622; height: 100%; }
        .studio-loop-row { display: flex; gap: .85rem; align-items: flex-start; margin: 1rem 0 0; }
        .studio-loop-row b { color: #b6a1f4; font-size: .75rem; font-family: monospace;
            border: 1px solid #44385b; border-radius: 7px; padding: .3rem .45rem; }
        .studio-loop-row strong { display: block; font-size: .85rem; color: #e3e8f3; }
        .studio-loop-row small { color: #a7b2c8; font-size: .76rem; }
        [class*="st-key-studio_card_"] { background: #121722; border: 1px solid #293044;
            border-radius: 14px; padding: 1.15rem; }
        .studio-feature-icon { display: inline-flex; align-items: center; justify-content: center;
            width: 34px; height: 34px; border-radius: 9px; background: #27243f; color: #baa9ff;
            font-family: monospace; font-size: 1.05rem; margin-bottom: .25rem; }
        .studio-empty { text-align: center; padding: 1.25rem .8rem; color: #a7b2c8; }
        .studio-empty h3 { color: #dfe5f1; font-size: 1.02rem; margin: .6rem 0 .4rem; }
        .studio-empty p { font-size: .85rem; margin: .2rem auto; max-width: 440px; }
        .studio-empty-symbol { display: inline-flex; width: 42px; height: 42px; align-items: center;
            justify-content: center; border: 1px dashed #4f526e; border-radius: 12px;
            color: #b8a7f4; font-size: 1.5rem; }
        .studio-result { border-left: 3px solid #ae9af8; padding-left: 1rem; margin: .4rem 0; }
        .studio-result p { color: #a7b2c8; margin: .25rem 0; font-size: .83rem; }
        .st-key-studio_quality h3 { color: #d4c5ff; font-size: 1.9rem;
            letter-spacing: -.04em; line-height: 1.2; }
        .studio-coming { font-size: .72rem; color: #c1aedf; letter-spacing: .08em; }
        .st-key-studio_answer textarea { line-height: 1.75; font-family: inherit; }
        .st-key-studio_shell button { min-height: 2.65rem; }
        button:focus-visible { outline: 2px solid #c0aeff !important; outline-offset: 3px; }
        @media (max-width: 760px) {
            .block-container { padding: 3.8rem 1rem 2rem; }
            .st-key-studio_hero { padding: 1.1rem; }
            .studio-loop { padding: .9rem; }
            [class*="st-key-studio_card_"] { padding: 1rem; }
        }
        @media (prefers-reduced-motion: reduce) { button { transition: none !important; } }
        </style>
        """
    )
