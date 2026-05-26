-- 服装面料RAG系统 - MySQL 冷存储
-- 执行: mysql -u root -p < app/storage/init_db.sql

CREATE DATABASE IF NOT EXISTS fabric_rag
  DEFAULT CHARACTER SET utf8mb4 DEFAULT COLLATE utf8mb4_unicode_ci;
USE fabric_rag;

CREATE TABLE IF NOT EXISTS users (
    id          VARCHAR(64)  PRIMARY KEY,
    username    VARCHAR(128) NOT NULL DEFAULT '',
    role        ENUM('admin','editor','viewer') NOT NULL DEFAULT 'viewer',
    created_at  TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at  TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS sessions (
    id              VARCHAR(64)  PRIMARY KEY,
    user_id         VARCHAR(64)  NOT NULL,
    title           VARCHAR(256) NOT NULL DEFAULT '',
    round_count     INT          NOT NULL DEFAULT 0,
    created_at      TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_active_at  TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    INDEX idx_user_last_active (user_id, last_active_at DESC)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS conversation_rounds (
    id              BIGINT       AUTO_INCREMENT PRIMARY KEY,
    session_id      VARCHAR(64)  NOT NULL,
    user_id         VARCHAR(64)  NOT NULL,
    round_index     INT          NOT NULL,
    query           TEXT         NOT NULL,
    answer          TEXT         NOT NULL,
    query_hash      VARCHAR(64)  NOT NULL,
    intent          VARCHAR(32)  DEFAULT '',
    created_at      TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE,
    FOREIGN KEY (user_id)     REFERENCES users(id) ON DELETE CASCADE,
    INDEX idx_session_round (session_id, round_index),
    INDEX idx_user_created (user_id, created_at DESC),
    INDEX idx_query_hash (query_hash)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS freq_qa (
    id              BIGINT       AUTO_INCREMENT PRIMARY KEY,
    question_hash   VARCHAR(64)  NOT NULL UNIQUE,
    question        TEXT         NOT NULL,
    answer          TEXT         NOT NULL,
    frequency       INT          NOT NULL DEFAULT 1,
    last_asked_at   TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    created_at      TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_frequency (frequency DESC),
    INDEX idx_last_asked (last_asked_at DESC)
) ENGINE=InnoDB;
