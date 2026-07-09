-- Схема и тестовые данные для mock-базы аккаунтов банка.
-- Запуск: docker cp этого файла в контейнер + psql -f (или переинициализация).
SET client_encoding = 'UTF8';

DROP TABLE IF EXISTS tickets, transactions, loans, cards, clients CASCADE;

-- ---------- Таблицы ----------
CREATE TABLE clients (
    id          SERIAL PRIMARY KEY,
    full_name   VARCHAR(100) NOT NULL,
    email       VARCHAR(100),
    phone       VARCHAR(20),
    balance     NUMERIC(12,2) NOT NULL DEFAULT 0,   -- текущий баланс основного счёта
    created_at  TIMESTAMP NOT NULL DEFAULT now()
);

CREATE TABLE cards (
    id           SERIAL PRIMARY KEY,
    client_id    INT NOT NULL REFERENCES clients(id),
    card_type    VARCHAR(20) NOT NULL,        -- Visa / Mastercard
    last4        CHAR(4) NOT NULL,
    status       VARCHAR(20) NOT NULL,         -- active / blocked / expired
    expiry_date  DATE NOT NULL
);

CREATE TABLE loans (
    id                 SERIAL PRIMARY KEY,
    client_id          INT NOT NULL REFERENCES clients(id),
    amount             NUMERIC(12,2) NOT NULL,      -- сумма кредита
    remaining          NUMERIC(12,2) NOT NULL,      -- остаток долга
    rate               NUMERIC(4,2) NOT NULL,       -- годовая ставка, %
    monthly_payment    NUMERIC(10,2) NOT NULL,
    next_payment_date  DATE NOT NULL
);

CREATE TABLE transactions (
    id           SERIAL PRIMARY KEY,
    client_id    INT NOT NULL REFERENCES clients(id),
    ts           TIMESTAMP NOT NULL,               -- дата/время операции
    amount       NUMERIC(12,2) NOT NULL,           -- + приход / - расход
    type         VARCHAR(20) NOT NULL,             -- purchase / withdrawal / transfer / deposit
    description  VARCHAR(200),
    status       VARCHAR(20) NOT NULL              -- completed / pending / declined
);

-- Заявки создаёт агент (изначально пусто)
CREATE TABLE tickets (
    id           SERIAL PRIMARY KEY,
    client_id    INT NOT NULL REFERENCES clients(id),
    intent       VARCHAR(60),                       -- тема из классификатора RuBERT
    priority     VARCHAR(10) NOT NULL DEFAULT 'normal',   -- low / normal / high
    status       VARCHAR(20) NOT NULL DEFAULT 'new',       -- new / in_progress / closed
    description  TEXT,
    created_at   TIMESTAMP NOT NULL DEFAULT now()
);

-- ---------- Тестовые клиенты ----------
INSERT INTO clients (full_name, email, phone, balance) VALUES
('Иван Петров',      'i.petrov@example.com',    '+79101112233', 45300.50),
('Мария Смирнова',   'm.smirnova@example.com',  '+79102223344', 1200.00),
('Алексей Кузнецов', 'a.kuznetsov@example.com', '+79103334455', 87650.00),
('Ольга Соколова',   'o.sokolova@example.com',  '+79104445566', 320.75),
('Дмитрий Волков',   'd.volkov@example.com',    '+79105556677', 15000.00),
('Елена Морозова',   'e.morozova@example.com',  '+79106667788', 5400.00);

-- ---------- Карты ----------
INSERT INTO cards (client_id, card_type, last4, status, expiry_date) VALUES
(1, 'Visa',       '4521', 'active',  '2027-08-31'),
(2, 'Mastercard', '7789', 'active',  '2026-11-30'),
(3, 'Visa',       '1043', 'active',  '2028-02-28'),
(3, 'Mastercard', '9920', 'active',  '2027-05-31'),
(4, 'Visa',       '3312', 'blocked', '2026-09-30'),   -- заблокированная карта
(5, 'Mastercard', '8845', 'active',  '2027-12-31'),
(6, 'Visa',       '2278', 'active',  '2026-07-31');    -- скоро истекает

-- ---------- Кредиты ----------
INSERT INTO loans (client_id, amount, remaining, rate, monthly_payment, next_payment_date) VALUES
(2, 300000.00,  184500.00, 14.90,  9800.00, '2026-07-15'),
(3, 1000000.00, 620000.00, 11.50, 21500.00, '2026-07-10'),
(5, 150000.00,   45000.00, 17.20,  7200.00, '2026-07-20');

-- ---------- Операции ----------
INSERT INTO transactions (client_id, ts, amount, type, description, status) VALUES
(1, '2026-06-20 10:15:00',  -1250.00, 'purchase',   'Пятёрочка',            'completed'),
(1, '2026-06-21 18:40:00',  -3400.00, 'purchase',   'OZON',                 'completed'),
(1, '2026-06-22 09:00:00',  60000.00, 'deposit',    'Зарплата',             'completed'),
(2, '2026-06-19 12:30:00',   -800.00, 'purchase',   'Аптека',               'completed'),
(2, '2026-06-22 20:10:00',  -5000.00, 'withdrawal', 'Снятие в банкомате',   'completed'),
(3, '2026-06-18 14:05:00', -25000.00, 'transfer',   'Перевод другу',        'completed'),
(3, '2026-06-22 11:20:00',  -1899.00, 'purchase',   'Wildberries',          'pending'),
(4, '2026-06-21 16:45:00',   -299.00, 'purchase',   'Подписка Яндекс.Плюс', 'completed'),
(5, '2026-06-22 13:00:00', -12000.00, 'purchase',   'М.Видео',              'declined'),   -- спорная операция
(5, '2026-06-20 08:30:00',   -450.00, 'purchase',   'Кофейня',              'completed'),
(6, '2026-06-22 19:15:00',  -2100.00, 'purchase',   'Лента',                'completed');
