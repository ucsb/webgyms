"""
WebGyms CLI — setup browser profiles for sites that require human verification.

    webgyms setup reddit.com amazon.com google.com
    webgyms setup --engine camoufox reddit.com
    webgyms setup --profile ~/.webgyms/myprofile reddit.com
"""

import argparse
import asyncio
import sys
from pathlib import Path

from webgyms.browser import Browser

DEFAULT_PROFILE = Path.home() / ".webgyms" / "profile"


def setup(args):
    """Open a visible browser so the user can solve CAPTCHAs. Cookies persist."""
    profile = Path(args.profile)
    profile.mkdir(parents=True, exist_ok=True)
    engine = args.engine
    sites = args.sites

    print(f"Engine:  {engine}")
    print(f"Profile: {profile}")
    print(f"Sites:   {', '.join(sites)}")
    print()
    print("A browser window will open. Solve any CAPTCHAs or login prompts.")
    print("When done with each site, press Enter here to continue.")
    print("Your session will be saved for future headless runs.")
    print()

    loop = asyncio.new_event_loop()
    browser = Browser(engine=engine, headless=False, profile_dir=str(profile))
    loop.run_until_complete(browser.launch())

    for site in sites:
        url = site if site.startswith("http") else f"https://{site}"
        print(f"→ Opening {url} ...")
        loop.run_until_complete(browser.goto(url))
        input(f"  Solve any challenges on {site}, then press Enter: ")
        print(f"  ✓ {site} — session saved")
        print()

    loop.run_until_complete(browser.close())
    loop.close()

    print(f"Done. Profile saved to: {profile}")
    print(f"Use it in your code:")
    print(f'  env = webgyms.make("Web-v0", engine="{engine}", profile_dir="{profile}", reward_fn=fn)')


def check(args):
    """Test if a site is accessible with the given engine."""
    profile = Path(args.profile) if args.profile else None
    engine = args.engine
    sites = args.sites

    loop = asyncio.new_event_loop()
    browser = Browser(engine=engine, headless=True,
                      profile_dir=str(profile) if profile else None)
    loop.run_until_complete(browser.launch())

    print(f"Engine: {engine}" + (f"  Profile: {profile}" if profile else ""))
    print()

    for site in sites:
        url = site if site.startswith("http") else f"https://{site}"
        try:
            loop.run_until_complete(browser.goto(url))
            loop.run_until_complete(asyncio.sleep(2))
            page_url = browser.url
            html = loop.run_until_complete(browser.page.content())
            blocked = any(w in html.lower() for w in
                         ["captcha", "challenge-platform", "verify you are human",
                          "prove you're not a robot", "access denied",
                          "please verify", "security check"])
            if "sorry" in page_url.lower() or "challenge" in page_url.lower():
                blocked = True
            status = "BLOCKED" if blocked else "OK"
            symbol = "✗" if blocked else "✓"
            print(f"  {symbol} {site:30s} {status:10s} {page_url[:50]}")
        except Exception as e:
            print(f"  ✗ {site:30s} ERROR      {str(e)[:50]}")

    loop.run_until_complete(browser.close())
    loop.close()


def main():
    parser = argparse.ArgumentParser(prog="webgyms", description="WebGyms CLI")
    sub = parser.add_subparsers(dest="command")

    # setup
    p_setup = sub.add_parser("setup", help="Open browser for human verification, save session")
    p_setup.add_argument("sites", nargs="+", help="Sites to set up (e.g. reddit.com google.com)")
    p_setup.add_argument("--engine", default="camoufox", choices=Browser.ENGINES)
    p_setup.add_argument("--profile", default=str(DEFAULT_PROFILE))

    # check
    p_check = sub.add_parser("check", help="Test if sites are accessible")
    p_check.add_argument("sites", nargs="+", help="Sites to check")
    p_check.add_argument("--engine", default="chromium", choices=Browser.ENGINES)
    p_check.add_argument("--profile", default=None)

    args = parser.parse_args()
    if args.command == "setup":
        setup(args)
    elif args.command == "check":
        check(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
