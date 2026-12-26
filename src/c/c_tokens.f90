! Tokens of C (N1570, 6.4). Every file is divided into tokens once. All lists of tokens stand in one array, see c_preprocessor.f90.
module c_tokens
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer, open_buffer, put_byte_to, put_text, put_decimal
  use names, only: enter_name, put_name
  use c_words, only: words, symbol_count
  use c_files, only: text, file_name, file_first, file_last
  implicit none
  private
  public :: token, pool, pool_top, open_tokens, put_token, read_file, token_of_text, stop_with, stop_with_name
  public :: k_end, k_name, k_number, k_character, k_text, k_symbol, k_other
  public :: message_file, message_line

  integer, parameter :: k_end = 0, k_name = 1, k_number = 2, k_character = 3, k_text = 4, k_symbol = 5, k_other = 6

  type :: token
    integer :: kind
    integer :: value                   ! number of the name. Numbers and texts are names, too, as they are written
    integer :: file, line
    logical :: space                   ! something separates it from the one before
    logical :: first                   ! of its line
    logical :: fixed                   ! no macro any more
  end type token

  type(token), allocatable :: pool(:)
  integer :: pool_top
  integer :: message_file, message_line              ! place of the present token
  type(buffer) :: word
  integer :: at, last, line                          ! position in the archive

contains

  subroutine open_tokens()
    allocate (pool(1000000))
    pool_top = 0
    call open_buffer(word, 1000)
    message_file = 0
    message_line = 0
  end subroutine open_tokens

  subroutine put_token(t)
    type(token), intent(in) :: t
    type(token), allocatable :: larger(:)
    integer :: i
    if (pool_top == size(pool)) then
      allocate (larger(2*pool_top))
      do i = 1, pool_top
        larger(i) = pool(i)
      end do
      call move_alloc(larger, pool)
    end if
    pool_top = pool_top + 1
    pool(pool_top) = t
  end subroutine put_token

  ! ------ Messages. The first error ends the translation

  subroutine stop_with(message)
    character(len=*), intent(in) :: message
    call stop_with_name(message, 0)
  end subroutine stop_with

  subroutine stop_with_name(message, name)
    character(len=*), intent(in) :: message
    integer, intent(in) :: name
    external :: put_error_byte
    integer :: i
    word%length = 0
    if (message_file > 0) then
      call put_name(word, words, file_name(message_file))
      call put_text(word, ':')
      call put_decimal(word, int(message_line, int64))
      call put_text(word, ': ')
    end if
    call put_text(word, message)
    if (name > 0) then
      call put_text(word, ' ')
      call put_name(word, words, name)
    end if
    call put_byte_to(word, 10)
    do i = 1, word%length
      call put_error_byte(ichar(word%c(i)))
    end do
    stop 1
  end subroutine stop_with_name

  ! ------ Characters

  function byte_at(i) result(b)
    integer, intent(in) :: i
    integer :: b
    b = -1
    if (i <= last) b = ichar(text%c(i))
  end function byte_at

  ! A backslash at the end of a line joins it with the next one (5.1.1.2)
  subroutine skip_joins()
    do while (byte_at(at) == 92)
      if (byte_at(at + 1) == 10) then
        at = at + 2
      else if (byte_at(at + 1) == 13 .and. byte_at(at + 2) == 10) then
        at = at + 3
      else
        exit
      end if
      line = line + 1
    end do
  end subroutine skip_joins

  subroutine take()                                  ! adds the character to the word
    call put_byte_to(word, byte_at(at))
    at = at + 1
    if (byte_at(at) == 92) call skip_joins()
  end subroutine take

  function is_letter(b) result(r)
    integer, intent(in) :: b
    logical :: r
    r = (b >= 97 .and. b <= 122) .or. (b >= 65 .and. b <= 90) .or. b == 95 .or. b == 36
  end function is_letter

  function is_digit(b) result(r)
    integer, intent(in) :: b
    logical :: r
    r = b >= 48 .and. b <= 57
  end function is_digit

  ! ------ Tokens

  subroutine read_file(f, first_token, last_token)
    integer, intent(in) :: f
    integer, intent(out) :: first_token, last_token
    type(token) :: t
    first_token = pool_top + 1
    at = file_first(f)
    last = file_last(f)
    line = 1
    t%file = f
    t%fixed = .false.
    t%first = .true.
    do
      call skip_space(t%space, t%first)
      if (at > last) exit
      t%line = line
      call read_token(t%kind, t%value)
      call put_token(t)
      t%first = .false.
    end do
    last_token = pool_top
  end subroutine read_file

  subroutine skip_space(space, first)
    logical, intent(out) :: space
    logical, intent(inout) :: first
    integer :: b
    space = .false.
    do while (at <= last)
      b = ichar(text%c(at))
      if (b == 92) then
        b = at
        call skip_joins()
        if (at == b) exit
      else if (b == 10) then
        line = line + 1
        first = .true.
        at = at + 1
      else if (b == 32 .or. (b >= 9 .and. b <= 13)) then
        at = at + 1
      else if (b == 47) then
        if (byte_at(at + 1) == 42) then              ! /* ... */
          at = at + 2
          do while (at < last)
            if (text%c(at) == '*' .and. text%c(at + 1) == '/') exit
            if (ichar(text%c(at)) == 10) line = line + 1
            at = at + 1
          end do
          at = at + 2
        else if (byte_at(at + 1) == 47) then
          do while (at <= last)
            if (ichar(text%c(at)) == 10) exit
            if (text%c(at) == '\') call skip_joins()
            at = at + 1
          end do
        else
          exit
        end if
      else
        exit
      end if
      space = .true.
    end do
  end subroutine skip_space

  subroutine read_token(kind, value)
    integer, intent(out) :: kind, value
    integer :: b, start, before
    b = byte_at(at)
    word%length = 0
    if (is_letter(b)) then
      if (b == 76 .and. (byte_at(at + 1) == 34 .or. byte_at(at + 1) == 39)) then
        call take()                                  ! L before a text or character
        call read_quoted(kind)
      else
        kind = k_name
        start = at
        do while (is_letter(byte_at(at)) .or. is_digit(byte_at(at)))
          at = at + 1
        end do
        if (byte_at(at) /= 92) then                  ! the usual case, without a copy
          call enter_name(words, text%c(start:at - 1), value)
          return
        end if
        at = start
        do while (is_letter(byte_at(at)) .or. is_digit(byte_at(at)))
          call take()
        end do
      end if
    else if (is_digit(b) .or. (b == 46 .and. is_digit(byte_at(at + 1)))) then
      kind = k_number
      do
        before = byte_at(at)
        call take()
        b = byte_at(at)
        if ((b == 43 .or. b == 45) .and. (before == 101 .or. before == 69 .or. before == 112 .or. before == 80)) cycle
        if (.not. (is_letter(b) .or. is_digit(b) .or. b == 46)) exit
      end do
    else if (b == 34 .or. b == 39) then
      call read_quoted(kind)
    else
      call read_symbol(kind)
    end if
    call enter_name(words, word%c(1:word%length), value)
  end subroutine read_token

  subroutine read_quoted(kind)
    integer, intent(out) :: kind
    integer :: quote
    quote = byte_at(at)
    kind = k_text
    if (quote == 39) kind = k_character
    call take()
    do while (byte_at(at) /= quote)
      if (at > last .or. byte_at(at) == 10) then     ! allowed in parts that are skipped
        kind = k_other
        return
      end if
      if (byte_at(at) == 92) call take()
      call take()
    end do
    call take()
  end subroutine read_quoted

  subroutine read_symbol(kind)                       ! the longest one that fits
    integer, intent(out) :: kind
    integer :: b, next
    kind = k_symbol
    b = byte_at(at)
    call take()
    next = byte_at(at)
    select case (b)
    case (40, 41, 91, 93, 123, 125, 59, 44, 58, 63, 126)              ! ( ) [ ] { } ; , : ? ~
      return
    case (46)                                        ! ...
      if (next == 46 .and. byte_at(at + 1) == 46) then
        call take()
        call take()
      end if
    case (43, 38, 124, 35)                           ! + & | #
      if (next == b .or. (next == 61 .and. b /= 35)) call take()
    case (45)                                        ! -
      if (next == b .or. next == 61 .or. next == 62) call take()
    case (42, 47, 37, 94, 33, 61)                    ! * / % ^ ! =
      if (next == 61) call take()
    case (60, 62)                                    ! < >
      if (next == b) then
        call take()
        next = byte_at(at)
      end if
      if (next == 61) call take()
    case default
      kind = k_other
    end select
  end subroutine read_symbol

  subroutine token_of_text(bytes, t)                 ! one token made by a macro
    character(len=1), intent(in) :: bytes(:)
    type(token), intent(inout) :: t
    integer :: b
    call enter_name(words, bytes, t%value)
    b = ichar(bytes(1))
    if (is_letter(b)) then
      t%kind = k_name
    else if (is_digit(b)) then
      t%kind = k_number
    else if (t%value <= symbol_count) then
      t%kind = k_symbol
    else
      t%kind = k_other
      if (b == 46) t%kind = k_number
    end if
  end subroutine token_of_text

end module c_tokens
