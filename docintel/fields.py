from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import re
import unicodedata


@dataclass(frozen=True)
class Field:
    key: str
    description: str
    kind: str
    labels: tuple[str, ...]
    rivals: tuple[str, ...] = ()
    locale: str = 'mdy'
    currency: str = 'USD'
    header: bool = False


TOTAL_RIVALS = ('balance due', 'amount due', 'previous balance', 'sub total', 'subtotal',
                'total tax', 'tax', 'gst', 'tender', 'cash', 'change', 'discount', 'net amount')
DATE_RIVALS = ('due date', 'payment due', 'order date', 'delivery date', 'ship date', 'print date')
SCHEMAS = {
    'receipt': (
        Field('company', 'Merchant or company that issued the receipt.', 'name',
              ('company name', 'merchant', 'store name'), ('customer name',), header=True),
        Field('date', 'Transaction date of the receipt.', 'date',
              ('transaction date', 'receipt date', 'sale date', 'date'), DATE_RIVALS, locale='dmy'),
        Field('total', 'Final amount for the current purchase after tax and discounts.', 'money',
              ('grand total', 'total amount', 'receipt total', 'total'), TOTAL_RIVALS, currency='MYR'),
    ),
    'invoice': (
        Field('invoice_total', 'Grand total billed on the current invoice.', 'money',
              ('current invoice total', 'invoice total', 'grand total', 'total amount', 'total'),
              TOTAL_RIVALS),
        Field('invoice_date', 'Issue date printed on the invoice.', 'date',
              ('invoice date', 'date issued', 'issue date', 'date'), DATE_RIVALS),
        Field('invoice_id', 'Identifier assigned to the current invoice.', 'identifier',
              ('invoice number', 'invoice no', 'invoice id', 'invoice #', 'invoice'),
              ('order number', 'order no', 'purchase order', 'contract number', 'account number')),
    ),
    'vrdu_ad_buy': (
        Field('gross_amount', 'Gross amount billed for the advertising purchase.', 'money',
              ('total gross amount', 'gross amount', 'gross total', 'gross', 'invoice total'), TOTAL_RIVALS),
        Field('contract_num', 'Contract or order number for the advertising purchase.', 'identifier',
              ('contract number', 'contract no', 'contract #', 'order number', 'order no', 'order #'),
              ('invoice number', 'invoice no', 'invoice #', 'account number')),
        Field('advertiser', 'Advertiser named in the purchase.', 'name',
              ('advertiser name', 'advertiser', 'client'), ('agency', 'agency name', 'station')),
    ),
    'registration': (
        Field('registrant_name', 'Name of the registered person or organization.', 'name',
              ('name of registrant', 'registrant name', 'registrant'),
              ('signer name', 'name of signer', 'foreign principal', 'representative name')),
        Field('file_date', 'Official filing or receipt date of the registration.', 'date',
              ('filing date', 'file date', 'date filed', 'received date', 'received'),
              ('signature date', 'date signed', 'effective date')),
        Field('registration_num', 'Identifier of the registration.', 'identifier',
              ('registration number', 'registration no', 'registration #', 'registration id'),
              ('reference number', 'file number')),
    ),
}

CURRENCY = r'(?:USD|MYR|INR|EUR|GBP|CAD|AUD|SGD|RM|US\$|\$|₹|€|£)'
NUMBER = r'(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d{1,2})?'
MONEY = re.compile(rf'(?<![\w.,/-])(?P<amount>\(?\s*-?\s*(?:{CURRENCY}\s*)?-?\s*{NUMBER}'
                   rf'(?:\s*{CURRENCY})?\)?)(?![\w.,/%-])', re.I)
TYPED_MONEY = re.compile(rf'(?P<negative>-)?\s*(?P<prefix>{CURRENCY})?\s*(?P<inner>-)?\s*'
                         rf'(?P<number>{NUMBER})\s*(?P<suffix>{CURRENCY})?', re.I)
MONTHS = {name.casefold(): number for number, name in enumerate(
    ('January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September',
     'October', 'November', 'December'), 1)}
MONTHS.update({name[:3]: num for name, num in list(MONTHS.items())})
MONTHS['sept'] = 9
MONTH = r'(?:' + '|'.join(sorted(MONTHS, key=len, reverse=True)) + r')\.?'
DATE = re.compile(rf'(?<!\w)(?:\d{{4}}[-/.]\d{{1,2}}[-/.]\d{{1,2}}|'
                  rf'\d{{1,2}}[-/.]\d{{1,2}}[-/.]\d{{2,4}}|'
                  rf'\d{{1,2}}[ -]+{MONTH}[ ,-]+\d{{2,4}}|'
                  rf'{MONTH}[ -]+\d{{1,2}}[ ,-]+\d{{2,4}})(?![\w/.-])', re.I)
IDENTIFIER = re.compile(r'[A-Za-z0-9][A-Za-z0-9._/-]*')


def clean(value: str) -> str:
    return ' '.join(unicodedata.normalize('NFKC', value).split())


def normalize(value: str, field: Field) -> str | None:
    value = clean(value)
    if field.kind == 'money':
        parenthesized = value.startswith('(') and value.endswith(')')
        match = TYPED_MONEY.fullmatch(value[1:-1].strip() if parenthesized else value)
        if not match:
            return None
        parts = match.groupdict()
        if sum(bool(flag) for flag in (parenthesized, parts['negative'], parts['inner'])) > 1:
            return None
        groups = parts['number'].partition('.')[0].split(',')
        if len(groups) > 1 and (len(groups[-1]) != 3 or
                                tuple(map(len, groups[1:-1])) not in
                                ((2,) * (len(groups) - 2), (3,) * (len(groups) - 2))):
            return None
        aliases = {'RM': 'MYR', 'US$': 'USD', '$': field.currency, '₹': 'INR', '€': 'EUR', '£': 'GBP'}
        currencies = [aliases.get(c.upper(), c.upper()) for c in (parts['prefix'], parts['suffix']) if c]
        if len(set(currencies)) > 1:
            return None
        amount = Decimal(parts['number'].replace(',', ''))
        if amount and (parenthesized or parts['negative'] or parts['inner']):
            amount = -amount
        return f'{currencies[0] if currencies else field.currency} {amount:.2f}'
    if field.kind == 'date':
        if not DATE.fullmatch(value):
            return None
        first, second, third = re.split(r'[-/.,\s]+', value)
        if first.casefold() in MONTHS:
            month, day, year = MONTHS[first.casefold()], int(second), int(third)
        elif second.casefold() in MONTHS:
            day, month, year = int(first), MONTHS[second.casefold()], int(third)
        elif len(first) == 4:
            year, month, day = int(first), int(second), int(third)
        else:
            day, month, year = int(first), int(second), int(third)
            if field.locale == 'mdy':
                day, month = month, day
        if year < 100 and len(third) == 2 and len(first) != 4:
            year += 2000 if year < 50 else 1900
        try:
            return date(year, month, day).isoformat()
        except ValueError:
            return None
    if field.kind == 'identifier':
        return value.upper() if IDENTIFIER.fullmatch(value) and any(c.isdigit() for c in value) else None
    return value.casefold() if any(c.isalpha() for c in value) else None


def answer(field: Field, value: str | None = None, *, status='review', reason=None) -> dict:
    if value is not None:
        normalized = normalize(value, field)
        return {'status': 'value' if normalized is not None else 'review', 'value': value,
                'normalized': normalized, 'reason': None if normalized is not None else 'bad_format'}
    return {'status': status, 'value': None, 'normalized': None, 'reason': reason}
