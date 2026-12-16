use late_delivery;
show tables;
CREATE TABLE predictions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    created_at DATETIME,
    scheduled_days INT,
    shipping_mode VARCHAR(30),
    order_hour INT,
    late_probability FLOAT,
    threshold FLOAT,
    prediction VARCHAR(10),
    actual_outcome VARCHAR(10) NULL
);

select * from predictions;
TRUNCATE TABLE late_delivery.predictions;
drop table predictions;

