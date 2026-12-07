from mesa import Model, DataCollector
import networkx as nx
import pandas as pd
import random
import math


class Employer:
    """Работодатель: источник общего шока для своих сотрудников."""
    def __init__(self, unique_id, model):
        self.unique_id = unique_id
        self.model = model
        self.employees = []      # список заёмщиков, работающих здесь
        self.stress = False      # находится ли компания в стрессе
        self.stress_left = 0     # сколько месяцев ещё продлится стресс

    def step(self):
        m = self.model
        if self.stress:
            self.stress_left -= 1
            if self.stress_left <= 0:
                self.stress = False
            return
        # Стресс наступает случайно или принудительно (сценарий шока крупного работодателя)
        forced = (self.unique_id == 0 and m.big_employer_share > 0 and m.month == m.forced_shock_month)
        if forced or m.rng.random() < m.stress_prob:
            self.stress = True
            self.stress_left = m.stress_duration
            # Часть сотрудников теряет работу
            share = m.forced_layoff_share if forced else m.layoff_share
            for b in self.employees:
                if b.employed and m.rng.random() < share:
                    b.employed = False
                    b.laid_off = True            # безработный из-за стресса работодателя
                    b.wage_owed = 0.0            # невыплаченная зарплата при увольнении теряется
                    b.last_employer_hit = m.month


class Borrower:
    """Заёмщик. Он же может быть поручителем у других заёмщиков."""
    def __init__(self, unique_id, model, income, expenses, payment, cash, term):
        self.unique_id = unique_id
        self.model = model
        self.income = income            # месячный доход
        self.expenses = expenses        # обязательные расходы
        self.payment = payment          # ежемесячный платёж по кредиту (аннуитет)
        self.cash = cash                # запас денег
        r = model.rate_m                # остаток долга = приведённая стоимость аннуитетных платежей
        self.balance = payment * (1 - (1 + r) ** (-term)) / r
        self.employer = None            # работодатель
        self.employed = True
        self.laid_off = False           # потерял работу из-за стресса работодателя
        self.wage_owed = 0.0            # задержанная зарплата (будет выплачена позже)
        self.guarantors = []            # id поручителей этого заёмщика
        self.guarantor_willing = {}     # {id поручителя: согласится ли заплатить}
        self.guarantees_given = 0       # за скольких заёмщиков он поручился
        self.overdue = 0                # месяцев непрерывной просрочки
        self.status = 0                 # 0 — платит, 1 — просрочка, 2 — дефолт
        self.loss = 0.0                 # потеря банка при дефолте (EAD × LGD)
        self.claim = 0.0                # непогашенная часть потери (взыскивается с поручителей)
        self.recovered = 0.0            # возмещено поручителями после дефолта
        self.default_month = None
        self.default_cause = ""
        # Для определения причины дефолта: месяц последнего события каждого типа
        self.last_employer_hit = -100   # увольнение или задержка зарплаты из-за работодателя
        self.last_guarantee_paid = -100 # заплатил за другого заёмщика
        self.last_own_shock = -100      # неожиданный расход

    def step(self):
        m = self.model

        # 1. Доход
        if self.employed:
            delayed = (self.employer is not None and self.employer.stress
                       and m.rng.random() < m.salary_delay_prob)
            if delayed:                                  # зарплата придёт позже, а не пропадёт
                self.wage_owed += self.income
                self.last_employer_hit = m.month
                income = 0
            else:
                income = self.income + self.wage_owed
                self.wage_owed = 0.0
        else:
            income = m.benefit_share * self.income       # пособие вместо зарплаты
            if m.rng.random() < m.find_job_prob:         # ищет работу
                self.employed = True
                self.laid_off = False
                self.employer = None                     # новая работа вне модели
        # 2. Расходы (обязательные + случайный неожиданный расход)
        spend = self.expenses
        if m.rng.random() < m.personal_shock_prob:
            spend += self.income * m.rng.uniform(0.5, 2.0)
            self.last_own_shock = m.month
        self.cash = max(0.0, self.cash + income - spend)

        # Дефолтный кредит больше не обслуживается; банк взыскивает потерю с поручителей
        if self.status == 2:
            self.collect_from_guarantors()
            return
        if self.balance <= 0.01:                          # кредит погашен
            self.status, self.overdue = 0, 0
            return

        # 3. Платёж по кредиту
        self.balance *= 1 + m.rate_m                      # проценты на остаток
        due = min(self.payment, self.balance)
        paid = False
        if self.cash >= due:
            self.cash -= due
            self.balance -= due
            paid = True
        elif self.overdue + 1 >= m.demand_delay:          # банк требует платёж у поручителя
            paid = self.pay_by_guarantor(due)
        # платёж внесён (заёмщиком или поручителем) — счётчик просрочки обнуляется
        self.overdue = 0 if paid else self.overdue + 1

        # 4. Статус кредита
        if self.overdue >= m.default_months:
            self.status = 2
            self.default_month = m.month
            self.loss = self.balance * m.lgd
            self.claim = self.loss
            self.default_cause = self.find_cause()
        elif self.overdue > 0:
            self.status = 1
        else:
            self.status = 0

    def pay_by_guarantor(self, amount):
        """Поручитель вносит один месячный платёж за заёмщика (если согласен и у него есть деньги)."""
        m = self.model
        for gid in self.guarantors:
            g = m.agents_dict[gid]
            if self.guarantor_willing[gid] and g.cash >= amount:
                g.cash -= amount
                g.last_guarantee_paid = m.month
                self.balance -= amount
                m.guarantor_total += amount
                return True
        return False

    def collect_from_guarantors(self):
        """После дефолта поручитель продолжает вносить платежи в счёт потери банка."""
        m = self.model
        if self.claim <= 0.01:
            return
        amount = min(self.payment, self.claim)
        for gid in self.guarantors:
            g = m.agents_dict[gid]
            if self.guarantor_willing[gid] and g.cash >= amount:
                g.cash -= amount
                g.last_guarantee_paid = m.month
                self.claim -= amount
                self.recovered += amount
                m.guarantor_total += amount
                return

    def find_cause(self):
        """Триггер дефолта: самое свежее событие за последние 6 месяцев.
        Заёмщик, который всё ещё безработен из-за работодателя, считается пострадавшим «сейчас»."""
        m = self.model
        employer_month = m.month if (not self.employed and self.laid_off) else self.last_employer_hit
        events = {"Шок работодателя": employer_month,
                  "Нагрузка поручителя": self.last_guarantee_paid,
                  "Собственный расход": self.last_own_shock}
        name, month = max(events.items(), key=lambda kv: kv[1])   # при равенстве — первый в списке
        if m.month - month <= m.attribution_window:
            return name
        return "Прочее (нет события в окне)"


class CreditRiskModel(Model):
    def __init__(self, n_borrowers=5000, n_employers=20, share_guaranteed=0.3,
                 max_guarantees=3, stress_prob=0.02, layoff_share=0.15,
                 big_employer_share=0.0, forced_shock_month=-1,
                 guarantor_pay_prob=0.7, personal_shock_prob=0.14,
                 employer_channel=True,
                 # второстепенные параметры (в окне — «Дополнительные параметры»)
                 income_median=2770, lgd=0.65, cash_buffer_months=0.8, find_job_prob=0.2,
                 stress_duration=4, default_months=3, loan_amount_mean=8700,
                 demand_delay=1, loan_rate_annual=0.15,
                 seed=None):
        super().__init__()
        self.rng = random.Random(seed)       # свой генератор: прогоны воспроизводимы
        self.n_borrowers = n_borrowers
        self.n_employers = n_employers
        self.share_guaranteed = share_guaranteed
        self.max_guarantees = max_guarantees
        self.stress_prob = stress_prob if employer_channel else 0.0
        self.layoff_share = layoff_share
        self.big_employer_share = big_employer_share
        self.forced_shock_month = forced_shock_month if employer_channel else -1
        self.guarantor_pay_prob = guarantor_pay_prob
        self.personal_shock_prob = personal_shock_prob
        self.employer_channel = employer_channel

        # Второстепенные параметры (допущения; в дипломе — данные банка)
        self.income_median = income_median              # медианный месячный доход
        self.lgd = lgd                                  # доля потерь при дефолте
        self.cash_buffer_months = cash_buffer_months    # средний запас денег в месячных доходах
        self.find_job_prob = find_job_prob              # вероятность найти работу за месяц
        self.stress_duration = stress_duration          # месяцев стресса у работодателя
        self.default_months = default_months            # дефолт: просрочка >= N месяцев (3 ~ 90 дней)
        self.loan_amount_mean = loan_amount_mean        # средняя сумма кредита, BYN
        self.demand_delay = demand_delay                # через сколько месяцев просрочки банк требует платёж у поручителя
        self.loan_rate_annual = loan_rate_annual        # годовая ставка по кредиту
        self.rate_m = (1 + loan_rate_annual) ** (1 / 12) - 1
        # Постоянные параметры (в окне не меняются)
        self.attribution_window = 6     # окно для определения причины дефолта, месяцев
        self.forced_layoff_share = 0.5  # доля увольнений при заданном шоке крупного работодателя
        self.salary_delay_prob = 0.3    # задержка зарплаты в месяц стресса
        self.benefit_share = 0.2        # пособие в долях дохода
        self.month = 0
        self.guarantor_total = 0.0      # сумма выплат поручителей

        # Создание работодателей
        self.employers = [Employer(i, self) for i in range(n_employers)]
        weights = [self.rng.paretovariate(1.2) for _ in range(n_employers)]

        # Создание заёмщиков
        self.agents_dict = {}
        for i in range(n_borrowers):
            income = self.rng.lognormvariate(math.log(income_median), 0.5)
            expenses = income * self.rng.uniform(0.4, 0.7)
            # сумма кредита (логнормальная, среднее loan_amount_mean) -> аннуитетный платёж;
            # платёж не может превышать половину дохода
            # запас денег: логнормальный, среднее = cash_buffer_months месячных доходов
            cash = income * self.rng.lognormvariate(math.log(max(cash_buffer_months, 0.01)) - 0.5 * 0.9 ** 2, 0.9)
            term = self.rng.randint(36, 60)
            amount = self.rng.lognormvariate(math.log(loan_amount_mean) - 0.5 * 0.8 ** 2, 0.8)
            payment = min(amount * self.rate_m / (1 - (1 + self.rate_m) ** (-term)), 0.5 * income)
            b = Borrower(i, self, income, expenses, payment, cash, term)
            # Работодатель: часть заёмщиков работает у крупнейшего (№0)
            if i < big_employer_share * n_borrowers:
                emp = self.employers[0]
            else:
                emp = self.rng.choices(self.employers, weights=weights)[0]
            b.employer = emp
            emp.employees.append(b)
            self.agents_dict[i] = b
        self.initial_debt = sum(b.balance for b in self.agents_dict.values())

        # Поручительство: граф «поручитель -> заёмщик»
        self.graph = nx.DiGraph()
        self.graph.add_nodes_from(range(n_borrowers))
        self.build_guarantees()

        # Сбор данных
        self.datacollector = DataCollector(
            model_reporters={
                "Overdue_Share": self.get_overdue_share,       # доля с просрочкой
                "Default_Share": self.get_default_share,       # доля дефолтов
                "Loss_Rate": self.get_loss_rate,               # потери, % от портфеля
                "Guarantor_Payments": self.get_guarantor_payments,
                "Stressed_Employers": self.get_stressed_employers,
                "Unemployed_Share": self.get_unemployed_share
            }
        )
        self.datacollector.collect(self)

    def build_guarantees(self):
        """Заёмщик с вероятностью share_guaranteed получает 1–2 поручителей.
        Один человек может поручиться не более чем за max_guarantees заёмщиков."""
        n = self.n_borrowers
        for b in self.agents_dict.values():
            if self.rng.random() >= self.share_guaranteed:
                continue
            n_g = 1 if self.rng.random() < 0.7 else 2
            for _ in range(n_g):
                candidates = [self.agents_dict[j] for j in self.rng.sample(range(n), min(10, n))]
                candidates = [g for g in candidates
                              if g.unique_id != b.unique_id
                              and g.unique_id not in b.guarantors
                              and g.guarantees_given < self.max_guarantees]
                if not candidates:
                    continue    # поручителя не нашлось (при малом лимите доля обеспеченных падает)
                # чем больше человек уже поручился, тем охотнее его просят (появляются «звёзды»)
                g = self.rng.choices(candidates, weights=[1 + c.guarantees_given for c in candidates])[0]
                b.guarantors.append(g.unique_id)
                b.guarantor_willing[g.unique_id] = self.rng.random() < self.guarantor_pay_prob
                g.guarantees_given += 1
                self.graph.add_edge(g.unique_id, b.unique_id)

    # ----- показатели -----
    def get_overdue_share(self):
        return sum(1 for a in self.agents_dict.values() if a.status >= 1) / self.n_borrowers

    def get_default_share(self):
        return sum(1 for a in self.agents_dict.values() if a.status == 2) / self.n_borrowers

    def get_loss_rate(self):
        return sum(a.loss - a.recovered for a in self.agents_dict.values()) / self.initial_debt

    def get_guarantor_payments(self):
        return self.guarantor_total

    def get_stressed_employers(self):
        return sum(1 for e in self.employers if e.stress)

    def get_unemployed_share(self):
        return sum(1 for a in self.agents_dict.values() if not a.employed) / self.n_borrowers

    # ----- ход модели -----
    def step(self):
        # Сначала работодатели (шоки), затем заёмщики в случайном порядке
        for e in self.employers:
            e.step()
        borrowers = list(self.agents_dict.values())
        self.rng.shuffle(borrowers)
        for b in borrowers:
            b.step()
        self.month += 1
        self.datacollector.collect(self)

    def run_model(self, n_steps=36):
        for _ in range(n_steps):
            self.step()

    # ----- имитированные данные -----
    def get_agents_dataframe(self):
        """Таблица по заёмщикам на конец моделирования (имитированная «выгрузка банка»)."""
        rows = []
        for a in self.agents_dict.values():
            rows.append({
                "id": a.unique_id, "income": round(a.income, 2), "expenses": round(a.expenses, 2),
                "payment": round(a.payment, 2), "cash": round(a.cash, 2),
                "employer_id": a.employer.unique_id if a.employer else -1,
                "employed": a.employed, "n_guarantors": len(a.guarantors),
                "guarantees_given": a.guarantees_given, "overdue_months": a.overdue,
                "status": a.status, "balance": round(a.balance, 2), "loss": round(a.loss, 2),
                "recovered": round(a.recovered, 2),
                "default_month": a.default_month, "default_cause": a.default_cause})
        return pd.DataFrame(rows)
