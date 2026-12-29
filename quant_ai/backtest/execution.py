"""Deterministic next-close fills and long-only cash-constrained paper ledger."""
from .domain import D,ZERO,ONE,BPS,floor_units,Position,PortfolioView,Fill,OrderOutcome,ActionCash


class Ledger:
    def __init__(self,cash):
        self.cash=D(cash)
        self.units={}

    def view(self,session,marks):
        positions=tuple(Position(s,q,marks[s]) for s,q in sorted(self.units.items()) if q>ZERO)
        nav=self.cash+sum((p.units*p.mark for p in positions),ZERO)
        if self.cash<ZERO or any(q<ZERO for q in self.units.values()) or nav<=ZERO:
            raise ValueError("Invalid portfolio ledger")
        return PortfolioView(session,self.cash,nav,positions)

    def action(self,event):
        symbol=event.instrument.symbol
        a=event.action
        old=self.units.get(symbol,ZERO)
        new=old*a.split_ratio
        self.units[symbol]=new
        dividend=new*a.dividend  # declared per post-split unit; ex-date proxy
        self.cash+=dividend
        return ActionCash(symbol,a.session,old,new,dividend,a.split_ratio)


class PaperExecution:
    def __init__(self,spec):
        self.spec=spec

    def execute(self,ledger,orders,marks,session):
        fills=[]; outcomes=[]
        slip=self.spec.slippage_bps/BPS
        rate=self.spec.commission_bps/BPS
        fixed=self.spec.fixed_fee

        def fill(order,q):
            ref=marks[order.symbol]
            price=ref*(ONE+slip if q>ZERO else ONE-slip)
            fee=fixed+abs(q*price)*rate
            cash=ledger.cash-q*price-fee
            units=ledger.units.get(order.symbol,ZERO)+q
            if units<ZERO or cash<ZERO: raise ValueError("Execution violates cash/long-only constraints")
            ledger.cash=cash
            ledger.units[order.symbol]=units
            fills.append(Fill(order.symbol,order.signal_session,session,q,ref,price,fee,abs(q*(price-ref))))
            outcomes.append(OrderOutcome(order,q,"filled" if q==order.units else "partial",
                                         "target quantity" if q==order.units else "cash/position constrained"))

        for order in sorted((o for o in orders if o.units<ZERO),key=lambda o:o.symbol):
            qty=min(-order.units,ledger.units.get(order.symbol,ZERO))
            proceeds=qty*marks[order.symbol]*(ONE-slip)*(ONE-rate)
            if qty<=ZERO or ledger.cash+proceeds<fixed:
                outcomes.append(OrderOutcome(order,ZERO,"rejected","insufficient units or fee cash"))
            else: fill(order,-qty)

        buys=sorted((o for o in orders if o.units>ZERO),key=lambda o:o.symbol)
        if buys:
            variable=sum((o.units*marks[o.symbol]*(ONE+slip)*(ONE+rate) for o in buys),ZERO)
            available=max(ZERO,ledger.cash-fixed*len(buys))
            scale=min(ONE,available/variable) if variable>ZERO else ZERO
            # Sell proceeds available first; reserve fixed fees and reduce buys pro rata.
            for o in buys:
                q=o.units if scale==ONE else floor_units(o.units*scale)
                unit_cost=marks[o.symbol]*(ONE+slip)*(ONE+rate)
                affordable=max(ZERO,ledger.cash-fixed)/unit_cost
                if q>affordable: q=floor_units(affordable)
                if q<=ZERO:
                    outcomes.append(OrderOutcome(o,ZERO,"rejected","insufficient cash"))
                else: fill(o,q)
        return tuple(fills),tuple(outcomes)
